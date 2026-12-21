"""Download and parse Landsat metadata from USGS.

This modules requires `GeoPandas <https://geopandas.org/>`_.
"""

import re

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj

from pycontrails.core import cache
from pycontrails.datalib.leo_utils import correction
from pycontrails.utils import dependencies

try:
    import geopandas as gpd
except ModuleNotFoundError as exc:
    dependencies.raise_module_not_found_error(
        name="landsat_metadata module",
        package_name="geopandas",
        module_not_found_error=exc,
        pycontrails_optional_package="sat",
    )

try:
    import shapely
    import shapely.ops
except ModuleNotFoundError as exc:
    dependencies.raise_module_not_found_error(
        name="landsat_metadata module",
        package_name="shapely",
        module_not_found_error=exc,
        pycontrails_optional_package="sat",
    )


def _split_antimeridian(polygon: shapely.Polygon) -> shapely.MultiPolygon:
    """Split a polygon into two polygons at the antimeridian.

    This implementation assumes that the passed polygon is actually situated
    on the antimeridian and does not simultaneously cross the meridian.
    """
    # Shift the x-coordinates of the polygon to the right
    # The `valid_poly` will not be valid if the polygon spans the meridian
    valid_poly = shapely.ops.transform(lambda x, y: (x if x >= 0.0 else x + 360.0, y), polygon)
    if not valid_poly.is_valid:
        raise ValueError("Invalid polygon before splitting at the antimeridian.")

    eastern_hemi = shapely.geometry.box(0.0, -90.0, 180.0, 90.0)
    western_hemi = shapely.geometry.box(180.0, -90.0, 360.0, 90.0)

    western_poly = valid_poly.intersection(western_hemi)
    western_poly = shapely.ops.transform(lambda x, y: (x - 360.0, y), western_poly)  # shift back
    eastern_poly = valid_poly.intersection(eastern_hemi)

    if not western_poly.is_valid or not eastern_poly.is_valid:
        raise ValueError("Invalid polygon after splitting at the antimeridian.")

    return shapely.MultiPolygon([western_poly, eastern_poly])


def _download_landsat_metadata() -> pd.DataFrame:
    """Download and parse the Landsat metadata CSV file from USGS.

    See `the USGS documentation <https://www.usgs.gov/landsat-missions/landsat-collection-2-metadata>`_
    for more details.
    """
    p = "https://landsat.usgs.gov/landsat/metadata_service/bulk_metadata_files/LANDSAT_OT_C2_L1.csv.gz"

    usecols = [
        "Display ID",
        "Ordering ID",
        "Collection Category",
        "Start Time",
        "Stop Time",
        "Day/Night Indicator",
        "Satellite",
        "Corner Upper Left Latitude",
        "Corner Upper Left Longitude",
        "Corner Upper Right Latitude",
        "Corner Upper Right Longitude",
        "Corner Lower Left Latitude",
        "Corner Lower Left Longitude",
        "Corner Lower Right Latitude",
        "Corner Lower Right Longitude",
    ]

    df = pd.read_csv(p, compression="gzip", usecols=usecols)

    # Convert column dtypes
    df["Start Time"] = pd.to_datetime(df["Start Time"], format="ISO8601")
    df["Stop Time"] = pd.to_datetime(df["Stop Time"], format="ISO8601")
    df["Display ID"] = df["Display ID"].astype("string[pyarrow]")
    df["Ordering ID"] = df["Ordering ID"].astype("string[pyarrow]")
    df["Collection Category"] = df["Collection Category"].astype("string[pyarrow]")
    df["Day/Night Indicator"] = df["Day/Night Indicator"].astype("string[pyarrow]")

    return df


def _landsat_metadata_to_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Convert Landsat metadata DataFrame to GeoDataFrame with polygons."""
    polys = shapely.polygons(
        df[
            [
                "Corner Upper Left Longitude",
                "Corner Upper Left Latitude",
                "Corner Upper Right Longitude",
                "Corner Upper Right Latitude",
                "Corner Lower Right Longitude",
                "Corner Lower Right Latitude",
                "Corner Lower Left Longitude",
                "Corner Lower Left Latitude",
                "Corner Upper Left Longitude",
                "Corner Upper Left Latitude",
            ]
        ]
        .to_numpy()
        .reshape(-1, 5, 2)
    )

    out = gpd.GeoDataFrame(
        df,
        geometry=polys,
        crs="EPSG:4326",
        columns=[
            "Display ID",
            "Ordering ID",
            "Collection Category",
            "Start Time",
            "Stop Time",
            "Day/Night Indicator",
            "Satellite",
            "geometry",
        ],
    )

    # Split polygons that cross the antimeridian
    invalid = ~out.is_valid
    out.loc[invalid, "geometry"] = out.loc[invalid, "geometry"].apply(_split_antimeridian)
    return out


def open_landsat_metadata(
    cachestore: cache.CacheStore | None = None, update_cache: bool = False
) -> gpd.GeoDataFrame:
    """Download and parse the Landsat metadata CSV file from USGS.

    By default, the metadata is cached in a disk cache store.

    Parameters
    ----------
    cachestore : cache.CacheStore | None, optional
        Cache store for Landsat metadata.
        Defaults to :class:`~pycontrails.core.cache.DiskCacheStore`.
    update_cache : bool, optional
        Force update to cached Landsat metadata. The remote file is updated
        daily, so this is useful to ensure you have the latest metadata.

    Returns
    -------
    gpd.GeoDataFrame
        Processed Landsat metadata. The ``geometry`` column contains polygons
        representing the footprints of the Landsat scenes.
    """
    if cachestore is None:
        cache_root = cache._get_user_cache_dir()
        cache_dir = f"{cache_root}/landsat_metadata"
        cachestore = cache.DiskCacheStore(cache_dir=cache_dir)

    cache_key = "LANDSAT_OT_C2_L1.pq"
    if cachestore.exists(cache_key) and not update_cache:
        return gpd.read_parquet(cachestore.path(cache_key))

    df = _download_landsat_metadata()
    gdf = _landsat_metadata_to_geodataframe(df)
    gdf.to_parquet(cachestore.path(cache_key), index=False)
    return gdf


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
