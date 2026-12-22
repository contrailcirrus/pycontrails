"""Parse Landsat metadata files."""

import re

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj

from pycontrails.datalib.leo_utils import correction


def parse_ephemeris_landsat(ang_content: str) -> pd.DataFrame:
    """Find the EPHEMERIS group in a ANG text file and extract the data arrays.

    Parameters
    ----------
    ang_content : str
        The content of the ANG file as a string.

    Returns
    -------
    pd.DataFrame
        A :class:`pandas.DataFrame` containing the ephemeris track with columns:
        - EPHEMERIS_TIME: Timestamps of the ephemeris data as datetime64[ns]
        - EPHEMERIS_ECEF_X: ECEF X coordinates.
        - EPHEMERIS_ECEF_Y: ECEF Y coordinates.
        - EPHEMERIS_ECEF_Z: ECEF Z coordinates.
    """

    # Find GROUP = EPHEMERIS, capture everything non-greedily (.*?) until END_GROUP = EPHEMERIS
    pattern = r"GROUP\s*=\s*EPHEMERIS\s*(.*?)\s*END_GROUP\s*=\s*EPHEMERIS"
    match = re.search(pattern, ang_content, flags=re.DOTALL)
    if match is None:
        raise ValueError("No data found for EPHEMERIS group in the ANG content.")
    ephemeris_content = match.group(1)

    pattern = r"EPHEMERIS_EPOCH_YEAR\s*=\s*(\d+)"
    match = re.search(pattern, ephemeris_content)
    if match is None:
        raise ValueError("No data found for EPHEMERIS_EPOCH_YEAR in the ANG content.")
    year = int(match.group(1))

    pattern = r"EPHEMERIS_EPOCH_DAY\s*=\s*(\d+)"
    match = re.search(pattern, ephemeris_content)
    if match is None:
        raise ValueError("No data found for EPHEMERIS_EPOCH_DAY in the ANG content.")
    day = int(match.group(1))

    pattern = r"EPHEMERIS_EPOCH_SECONDS\s*=\s*(\d+\.\d+)"
    match = re.search(pattern, ephemeris_content)
    if match is None:
        raise ValueError("No data found for EPHEMERIS_EPOCH_SECONDS in the ANG content.")
    seconds = float(match.group(1))

    t0 = (
        pd.Timestamp(year=year, month=1, day=1).as_unit("ns")  # pandas 3.0 uses us
        + pd.Timedelta(days=day - 1)
        + pd.Timedelta(seconds=seconds)
    )

    # Find all the EPHEMERIS_* arrays
    array_patterns = {
        "EPHEMERIS_TIME": r"EPHEMERIS_TIME\s*=\s*\((.*?)\)",
        "EPHEMERIS_ECEF_X": r"EPHEMERIS_ECEF_X\s*=\s*\((.*?)\)",
        "EPHEMERIS_ECEF_Y": r"EPHEMERIS_ECEF_Y\s*=\s*\((.*?)\)",
        "EPHEMERIS_ECEF_Z": r"EPHEMERIS_ECEF_Z\s*=\s*\((.*?)\)",
    }

    arrays = {}
    for key, pattern in array_patterns.items():
        match = re.search(pattern, ephemeris_content, flags=re.DOTALL)
        if match is None:
            raise ValueError(f"No data found for {key} in the ANG content.")
        data_str = match.group(1)

        data_list = [float(x.strip()) for x in data_str.split(",")]
        if key == "EPHEMERIS_TIME":
            data_list = [t0 + pd.Timedelta(seconds=t) for t in data_list]
        arrays[key] = data_list

    return pd.DataFrame(arrays)


def is_odd_detector(
    vaa: npt.ArrayLike, ephemeris: pd.DataFrame, utm_crs: pyproj.CRS
) -> npt.NDArray[np.bool_]:
    """Determine pixels scanned by odd detectors."""
    ephemeris_utm = correction.ephemeris_ecef_to_utm(ephemeris, utm_crs)
    eph_angle_radians = -np.arctan2(ephemeris_utm["y"].diff(), ephemeris_utm["x"].diff())
    avg_eph_angle = (eph_angle_radians * 180.0 / np.pi).mean()
    return (vaa > avg_eph_angle) | (vaa < avg_eph_angle - 180.0)


def get_scan_time(
    ang_content: str,
    band: str,
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
) -> npt.NDArray[np.datetime64]:
    """Return the scan time at the given (x, y) coordinates in a band.

    Computed from the ANG file's polynomials for each sensor chip assembly (SCA),
    with the surface at height 0.

    Parameters
    ----------
    ang_content : str
        The content of the ANG file as a string.
    band : str
        Band name, for example ``"B3"``.
    x : npt.NDArray[np.floating]
        The x-coordinates of the pixels in the dataset's coordinate system.
    y : npt.NDArray[np.floating]
        The y-coordinates of the pixels in the dataset's coordinate system.

    Returns
    -------
    npt.NDArray[np.datetime64]
        The scan time of each pixel, ``NaT`` where ``x`` or ``y`` is NaN or the pixel is
        outside the raw samples of every detector.
    """
    # Match lines "NAME = number" or "NAME = (number, number, ...)"
    pattern = r"^\s*(\w+)\s*=\s*(\([^)]*\)|-?[\d.]+(?:[eE][-+]?\d+)?)\s*$"
    ang = {
        key: np.array(value.strip("()").split(","), dtype=float)
        for key, value in re.findall(pattern, ang_content, flags=re.MULTILINE)
    }

    # Find the first ephemeris time
    eph_start = (
        pd.Timestamp(year=int(ang["EPHEMERIS_EPOCH_YEAR"][0].item()), month=1, day=1)
        + pd.Timedelta(days=ang["EPHEMERIS_EPOCH_DAY"][0].item() - 1)
        + pd.Timedelta(seconds=ang["EPHEMERIS_EPOCH_SECONDS"][0].item())
    )

    # Row and column of each point in the band's grid, from the upper-left pixel center
    # Row increases southward, column eastward
    prefix = f"BAND{int(band.removeprefix('B')):02d}_"
    pixel_size = ang[prefix + "PIXEL_SIZE"][0]
    row = (ang["UL_CORNER"][1] - y) / pixel_size
    col = (x - ang["UL_CORNER"][0]) / pixel_size

    # Each SCA is a strip of detectors lying across the track. As the satellite moves, the
    # strip records one row every LINE_TIME.
    # A point's L1R line counts the rows recorded before it, which allows us to compute the time.
    # The L1R sample determines which detector in the strip recorded it.
    sca_width = ang[prefix + "NUM_L1R_SAMPS"][0]

    # Loop over SCAs
    scan_line = np.full(np.shape(x), np.nan)
    max_depth = np.full(np.shape(x), -np.inf)
    for sca in ang[prefix + "SCA_LIST"].astype(int):
        sca_prefix = f"{prefix}SCA{sca:02d}_"

        # Polynomial inputs
        mean_l1t = ang[sca_prefix + "MEAN_L1T_LINE_SAMP"]
        mean_l1r = ang[sca_prefix + "MEAN_L1R_LINE_SAMP"]
        drow = row - mean_l1t[0]
        dcol = col - mean_l1t[1]
        dh = -ang[sca_prefix + "MEAN_HEIGHT"][0]
        terms = (drow, dcol, dh, drow * dcol)

        # L1R line and sample, each is a ratio of polynomials in the offsets
        l1r_line_samp = []
        for name, mean in zip(("LINE", "SAMP"), mean_l1r, strict=True):
            num = ang[f"{sca_prefix}{name}_NUM_COEF"]
            den = ang[f"{sca_prefix}{name}_DEN_COEF"]
            numerator = num[0] + sum(n * t for n, t in zip(num[1:], terms, strict=True))
            denominator = 1.0 + sum(d * t for d, t in zip(den, terms, strict=True))
            l1r_line_samp.append(mean + numerator / denominator)
        l1r_line, l1r_samp = l1r_line_samp

        # L1R samples from the SCA's nearer edge
        depth = np.minimum(l1r_samp + 0.5, sca_width - 0.5 - l1r_samp)

        # Use this SCA where it covers the point farther from its edge than earlier SCAs
        deeper = (depth >= 0.0) & (depth > max_depth)
        scan_line = np.where(deeper, l1r_line, scan_line)
        max_depth = np.where(deeper, depth, max_depth)

    seconds = ang[prefix + "START_TIME"][0] + scan_line * ang[prefix + "LINE_TIME"][0]
    return (eph_start + pd.to_timedelta(seconds, unit="s")).to_numpy("datetime64[ns]")
