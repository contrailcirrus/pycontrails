"""Support for Sentinel-2 imagery retrieval through Google Cloud Platform.

Scenes are found with the Element 84 `Earth Search <https://earth-search.aws.element84.com/v1>`__
STAC server, which lists Sentinel products from November 2016 onward.
"""

from __future__ import annotations

import concurrent.futures
import functools
from collections.abc import Iterable
from typing import Any
from xml.etree import ElementTree

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from pycontrails.core import Flight, GeoVectorDataset, cache
from pycontrails.datalib.leo_utils import correction, search
from pycontrails.datalib.leo_utils.sentinel_metadata import (
    _band_id,
    get_detector_id,
    get_time_delay_detectors,
    parse_ephemeris_sentinel,
    parse_high_res_detector_mask,
    parse_high_res_viewing_incidence_angles,
    parse_sensing_time,
    parse_sentinel_crs,
    read_image_coordinates,
)
from pycontrails.datalib.leo_utils.vis import equalize, normalize
from pycontrails.utils import dependencies

try:
    import gcsfs
except ModuleNotFoundError as exc:
    dependencies.raise_module_not_found_error(
        name="sentinel module",
        package_name="gcsfs",
        module_not_found_error=exc,
        pycontrails_optional_package="sat",
    )

try:
    import pyproj
except ModuleNotFoundError as exc:
    dependencies.raise_module_not_found_error(
        name="sentinel module",
        package_name="pyproj",
        module_not_found_error=exc,
        pycontrails_optional_package="sat",
    )

try:
    import shapely.geometry
except ModuleNotFoundError as exc:
    dependencies.raise_module_not_found_error(
        name="sentinel module",
        package_name="shapely",
        module_not_found_error=exc,
        pycontrails_optional_package="sat",
    )

try:
    import rasterio
    import rasterio.windows
except ModuleNotFoundError as exc:
    dependencies.raise_module_not_found_error(
        name="sentinel module",
        package_name="rasterio",
        module_not_found_error=exc,
        pycontrails_optional_package="sat",
    )


#: Element 84 Earth Search STAC server
STAC_URL = "https://earth-search.aws.element84.com/v1"

#: STAC collection of Sentinel-2 Level-1C products
STAC_COLLECTION = "sentinel-2-l1c"

#: Default Sentinel channels to use if none are specified.
#: These are visible bands for producing a true color composite.
DEFAULT_BANDS = ["B02", "B03", "B04"]

#: Strip this prefix from GCP URLs when caching Sentinel files locally
GCP_STRIP_PREFIX = "gs://gcp-public-data-sentinel-2/"


def query(
    start_time: np.datetime64,
    end_time: np.datetime64,
    extent: str | None = None,
) -> pd.DataFrame:
    """Find Sentinel-2 imagery within spatiotemporal region of interest.

    Parameters
    ----------
    start_time : np.datetime64
        Start of time period for search
    end_time : np.datetime64
        End of time period for search
    extent : str | None, optional
        Spatial region of interest as a GeoJSON string. If not provided, defaults
        to a global extent.

    Returns
    -------
    pd.DataFrame
        Query results in pandas DataFrame
    """
    if extent is None:
        return _search(start_time, end_time, None)

    geometry = shapely.from_geojson(extent)
    scenes = _search(start_time, end_time, search.geometry_bbox(geometry))

    # The STAC search uses the extent's bounding box; keep only scenes that intersect the extent
    filt = shapely.intersects(scenes["geometry"], geometry)
    return scenes[filt].reset_index(drop=True)


def intersect(flight: Flight) -> pd.DataFrame:
    """Find Sentinel-2 imagery intersecting the flight track.

    This function will return all scenes whose footprint includes the flight
    position interpolated to the scene's sensing time.

    Parameters
    ----------
    flight : Flight
        Flight for intersection

    Returns
    -------
    pd.DataFrame
        Query results in pandas DataFrame
    """
    scenes = _search(flight.time_start, flight.time_end, search.vector_bbox(flight))
    return search.intersect_scenes(scenes, flight)


def _search(
    start_time: np.datetime64 | pd.Timestamp,
    end_time: np.datetime64 | pd.Timestamp,
    bbox: tuple[float, float, float, float] | None,
) -> pd.DataFrame:
    """Return Sentinel-2 Level-1C scenes from the Earth Search STAC server."""
    items = search.stac_search(STAC_URL, STAC_COLLECTION, start_time, end_time, bbox)
    props = [item["properties"] for item in items]

    scenes = pd.DataFrame(
        {
            "id": [item["id"] for item in items],
            "base_url": [_base_url(p) for p in props],
            "granule_id": [_granule_id(p) for p in props],
            "platform": [p["platform"] for p in props],
            "sensing_time": pd.to_datetime(
                [p["datetime"] for p in props], format="ISO8601"
            ).tz_localize(None),
            "processing_baseline": [p["s2:processing_baseline"] for p in props],
            "sun_elevation": [p["view:sun_elevation"] for p in props],
            "cloud_cover": [p["eo:cloud_cover"] for p in props],
            "geometry": [shapely.geometry.shape(item["geometry"]) for item in items],
        }
    )
    return scenes.sort_values("sensing_time").reset_index(drop=True)


def _base_url(props: dict[str, Any]) -> str:
    """Return the URL of a product in the Google Cloud Storage bucket from STAC properties."""
    zone = props["mgrs:utm_zone"]
    band = props["mgrs:latitude_band"]
    square = props["mgrs:grid_square"]
    product = props["s2:product_uri"]
    # Need to zero-pad the UTM zone (tiles/05/..., not tiles/5/...)
    return f"{GCP_STRIP_PREFIX}tiles/{zone:02d}/{band}/{square}/{product}"


def _granule_id(props: dict[str, Any]) -> str:
    """Return the granule directory name, ``L1C_T<tile>_A<orbit>_<datastrip start>``.

    Earth Search gives the long granule ID as ``s2:granule_id`` or ``s2:tile_id``.
    """
    granule = props.get("s2:granule_id") or props["s2:tile_id"]
    parts = granule.split("_")
    tile = parts[-2]
    orbit = parts[-3]
    sensing_start = props["s2:datastrip_id"].split("_")[-2].removeprefix("S")
    return f"L1C_{tile}_{orbit}_{sensing_start}"


class Sentinel:
    """Support for Sentinel-2 data handling.

    Parameters
    ----------
    base_url : str
        Base URL of Sentinel-2 scene. To find URLs for Sentinel-2 scenes at
        specific locations and times, see :func:`query` and :func:`intersect`.
    granule_id : str
        Granule ID of Sentinel-2 scene. To find URLs for Sentinel-2 scenes at
        specific locations and times, see :func:`query` and :func:`intersect`.
    bands : str | Iterable[str] | None
        Set of bands to retrieve. The 13 possible bands are represented by
        the string "B01" to "B12" plus "B8A". For the true color scheme, set
        ``bands=("B02", "B03", "B04")``. By default, bands for the true color scheme
        are used. Bands must share a common resolution. The resolutions of each band are:

        - B02-B04, B08: 10 m
        - B05-B07, B8A, B11, B12: 20 m
        - B01, B09, B10: 60 m

    cachestore : cache.CacheStore | None, optional
        Cache store for Landsat data. If None, a :class:`~pycontrails.DiskCacheStore` is used.

    See Also
    --------
    query
    intersect
    """

    def __init__(
        self,
        base_url: str,
        granule_id: str,
        bands: str | Iterable[str] | None = None,
        cachestore: cache.CacheStore | None = None,
    ) -> None:
        self.base_url = base_url
        self.granule_id = granule_id
        self.bands = _parse_bands(bands)
        _check_band_resolution(self.bands)
        self.fs = gcsfs.GCSFileSystem(token="anon")

        if cachestore is None:
            cache_root = cache._get_user_cache_dir()
            cache_dir = f"{cache_root}/sentinel"
            cachestore = cache.DiskCacheStore(cache_dir=cache_dir)
        self.cachestore = cachestore

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"Sentinel(base_url='{self.base_url}',\n"
            f"\tgranule_id='{self.granule_id}',\n"
            f"\tbands={sorted(self.bands)})"
        )

    def get(
        self,
        reflective: str = "reflectance",
        bounds: tuple[float, float, float, float] | None = None,
    ) -> xr.Dataset:
        """Retrieve Sentinel-2 imagery.

        Parameters
        ----------
        reflective : str, optional
            Set to "raw" to return raw values or "reflectance" for rescaled reflectances.
            By default, return reflectances.
        bounds : tuple[float, float, float, float] | None, optional
            Return only the pixels with centers inside ``(x_min, y_min, x_max, y_max)``, in the
            CRS of the image. The full image of each band is downloaded and cached either way.
            By default, return the full image.

        Returns
        -------
        xr.Dataset
            Dataset of Sentinel-2 data.
        """
        available = ("raw", "reflectance")
        if reflective not in available:
            msg = f"reflective band processing must be one of {available}"
            raise ValueError(msg)

        with concurrent.futures.ThreadPoolExecutor() as pool:
            pool.map(self._get_jp2, self.bands)  # download to the cachestore

        data = {band: self._get(band, reflective, bounds) for band in self.bands}
        return xr.Dataset(data)

    def rescale(
        self, raw: npt.NDArray[np.uint16], band: str, processing: str = "reflectance"
    ) -> npt.NDArray[np.uint16] | npt.NDArray[np.floating]:
        """Convert raw values of a band to the processing of :meth:`get`."""
        _, safe_meta_path = self._get_meta()
        return _rescale(raw, safe_meta_path, band, processing)

    def get_viewing_angle_metadata(self, scale: int = 10, band: str = "B03") -> xr.Dataset:
        """Return the dataset with viewing angles.

        See
        :func:`~pycontrails.datalib.leo_utils.sentinel_metadata.parse_high_res_viewing_incidence_angles`
        for details.
        """
        granule_meta_path, _ = self._get_meta()
        detector_band_path = self._get_detector_mask_file(band)
        return parse_high_res_viewing_incidence_angles(
            granule_meta_path, detector_band_path, scale=scale, band=band
        )

    def get_detector_id(
        self, x: npt.NDArray[np.floating], y: npt.NDArray[np.floating], band: str = "B03"
    ) -> npt.NDArray[np.integer]:
        """Return the detector_id of the Sentinel-2 detector that imaged the given points.

        Parameters
        ----------
        x : npt.NDArray[np.floating]
            x coordinates of points in the Sentinel-2 image CRS
        y : npt.NDArray[np.floating]
            y coordinates of points in the Sentinel-2 image CRS
        band : str, optional
            Spectral band whose detector footprint is used. Default is "B03".

        Returns
        -------
        npt.NDArray[np.integer]
            Detector IDs for each point. If a point is outside the image, the detector ID is 0.
        """
        granule_sink, _ = self._get_meta()
        detector_band_sink = self._get_detector_mask_file(band)
        return get_detector_id(detector_band_sink, granule_sink, x, y, band)

    def get_detector_mask(
        self, band: str = "B03", bounds: tuple[float, float, float, float] | None = None
    ) -> xr.DataArray:
        """Return the ID (1 to 12) of the detector that scanned each pixel of a band, else 0.

        Parameters
        ----------
        band : str, optional
            Spectral band whose detector footprint and pixel grid are used. Default is "B03".
        bounds : tuple[float, float, float, float] | None, optional
            Return only the pixels with centers inside ``(x_min, y_min, x_max, y_max)``, in the
            CRS of the image. By default, return the full mask.

        Returns
        -------
        xr.DataArray
            Detector IDs on the pixel grid of the band.
        """
        granule_sink, _ = self._get_meta()
        detector_band_sink = self._get_detector_mask_file(band)
        x, y = read_image_coordinates(granule_sink, band)
        window = _bounds_window(x, y, bounds)
        rows, cols = window.toslices()

        if detector_band_sink.endswith(".jp2"):
            with rasterio.open(detector_band_sink) as src:
                mask = src.read(1, window=window)
        else:
            mask = parse_high_res_detector_mask(
                detector_band_sink, granule_sink, scale=1, band=band
            )[rows, cols]

        return xr.DataArray(mask, coords={"y": y[rows], "x": x[cols]}, dims=("y", "x"))

    def get_time_delay_detector(
        self, detector_id: npt.NDArray[np.integer], band: str = "B03"
    ) -> npt.NDArray[np.timedelta64]:
        """Return the time delay for the given detector IDs."""
        datastrip_sink, _ = self._get_correction_meta()
        delays = get_time_delay_detectors(datastrip_sink, band)

        # Map the delays to the input array
        unique_ids, inverse = np.unique(detector_id, return_inverse=True)

        # Get offsets for each unique detector
        offset_list = []
        for did in unique_ids:
            if did == 0:
                offset_list.append(np.timedelta64("NaT", "ns"))
            else:
                offset_list.append(delays.get(did, np.timedelta64("NaT", "ns")))
        offset_values = np.array(offset_list, dtype="timedelta64[ns]")

        # Map back to the original array
        return offset_values[inverse]

    def get_ephemeris(self) -> pd.DataFrame:
        """Return the satellite ephemeris as a :class:`pandas.DataFrame`."""
        datastrip_sink, _ = self._get_correction_meta()

        return parse_ephemeris_sentinel(datastrip_sink)

    def get_crs(self) -> pyproj.CRS:
        """Return the CRS of the satellite image."""
        granule_meta_path, _ = self._get_meta()
        return parse_sentinel_crs(granule_meta_path)

    def get_sensing_time(self) -> pd.Timestamp:
        """Return the sensing_time of the satellite image as a naive UTC timestamp."""
        granule_meta_path, _ = self._get_meta()
        return parse_sensing_time(granule_meta_path).tz_localize(None)

    def colocate(
        self,
        vector: GeoVectorDataset,
        group_by: str | list[str] | None = None,
        variables: list[str] | None = None,
        band: str = "B03",
    ) -> pd.DataFrame:
        """Colocate groups of waypoints with satellite image pixels.

        Each group is colocated as in :meth:`colocate_flight`.

        Parameters
        ----------
        vector : GeoVectorDataset
            Waypoints.
        group_by : str | list[str] | None, optional
            Columns of ``vector`` that identify groups, for example ``"flight_id"`` for
            flights or ``["flight_id", "waypoint"]`` for advected waypoints. If None,
            ``vector`` is one group.
        variables : list[str] | None, optional
            Variables of ``vector`` to interpolate to the scan time.
        band : str, optional
            Spectral band to use for geometry parsing. Default is "B03".

        Returns
        -------
        pd.DataFrame
            One row per group imaged by the satellite, with the ``group_by`` columns, the
            ``x`` and ``y`` coordinates in the satellite image CRS, the scan ``time``, and
            ``longitude``, ``latitude``, ``altitude``, and ``variables`` at that time.
        """
        crs = self.get_crs()
        ds_angles = self.get_viewing_angle_metadata(band=band)
        ephemeris = self.get_ephemeris()

        x, y = correction.parallax_correct(vector, crs, ds_angles)
        offset = self.get_time_delay_detector(self.get_detector_id(x, y, band), band=band)
        scan_time = correction.estimate_scan_time(ephemeris, crs, x, y) + offset
        return correction.colocate(vector, x, y, scan_time, group_by, variables)

    def colocate_flight(
        self,
        flight: Flight,
        band: str = "B03",
    ) -> tuple[float, float, np.datetime64]:
        """Colocate a flight track with satellite image pixels.

        This function first projects flight waypoints into the UTM coordinate system
        of the satellite image, then applies a viewing angle correction to estimate
        the actual ground position imaged by the satellite. Next, the scan time for
        each point is estimated based on the satellite meta data. Finally, the
        point along the flight track is found where the flight time matches the
        satellite scan time.

        Parameters
        ----------
        flight : Flight
            The flight object.
        band : str, optional
            Spectral band to use for geometry parsing. Default is "B03".

        Returns
        -------
        tuple[float, float, np.datetime64]
            A tuple containing the x and y coordinates of the flight position in the
            satellite image CRS, and the corrected sensing_time of the satellite image.
        """
        df = self.colocate(flight, band=band)
        if df.empty:
            msg = "Flight track does not overlap with satellite image in time."
            raise ValueError(msg)

        x = df["x"].iloc[0].item()
        y = df["y"].iloc[0].item()
        return x, y, df["time"].iloc[0].to_datetime64()

    # -------------------------------------------------------------------------------------

    def _get(
        self,
        band: str,
        processing: str,
        bounds: tuple[float, float, float, float] | None,
    ) -> xr.DataArray:
        """Download Sentinel-2 band to the :attr:`cachestore` and return processed data."""
        jp2_path = self._get_jp2(band)
        granule_meta_path, safe_meta_path = self._get_meta()
        return _read(jp2_path, granule_meta_path, safe_meta_path, band, processing, bounds)

    def _get_jp2(self, band: str) -> str:
        """Download Sentinel-2 imagery and return path to cached file."""
        fs = self.fs
        base_url = self.base_url
        granule_id = self.granule_id
        prefix = f"{base_url}/GRANULE/{granule_id}/IMG_DATA"
        files = fs.ls(prefix)

        urls = [f"gs://{f}" for f in files if f.endswith(f"{band}.jp2")]
        if len(urls) > 1:
            msg = f"Multiple image files found for band {band}"
            raise ValueError(msg)
        if len(urls) == 0:
            msg = f"No image files found for band {band}"
            raise ValueError(msg)
        url = urls[0]

        sink = self.cachestore.path(url.removeprefix(GCP_STRIP_PREFIX))
        if not self.cachestore.exists(sink):
            fs.get(url, sink)
        return sink

    def _get_meta(self) -> tuple[str, str]:
        """Download Sentinel-2 metadata files and return path to cached files.

        Note that two XML files must be retrieved: one inside the GRANULE
        subdirectory, and one at the top level of the SAFE archive.
        """
        granule_sink, safe_sink, _, _ = self._meta_paths
        return granule_sink, safe_sink

    def _get_correction_meta(self) -> tuple[str, str]:
        """Download the datastrip metadata and the B03 detector mask and return their paths."""
        _, _, datastrip_sink, detector_band_sink = self._meta_paths
        return datastrip_sink, detector_band_sink

    def _detector_mask_url(self, band: str) -> str:
        """Return the URL of the detector mask of a band, preferring JP2 over GML."""
        qi_data_url = f"{self.base_url}/GRANULE/{self.granule_id}/QI_DATA/"
        mask_files = [f for f in self.fs.ls(qi_data_url) if f"MSK_DETFOO_{band}" in f]
        for ext in (".jp2", ".gml"):
            for f in mask_files:
                if f.endswith(ext):
                    return f
        raise FileNotFoundError(f"No .jp2 or .gml {band} detector mask found in {qi_data_url}")

    def _get_detector_mask_file(self, band: str) -> str:
        """Download the detector mask of a band and return the path to the cached file."""
        url = self._detector_mask_url(band)
        sink = self.cachestore.path(url.removeprefix(GCP_STRIP_PREFIX))
        if not self.cachestore.exists(sink):
            self.fs.get(url, sink)
        return sink

    @functools.cached_property
    def _meta_paths(self) -> tuple[str, str, str, str]:
        """Download the granule, SAFE and datastrip metadata and the B03 detector mask concurrently.

        Return the paths of the cached files.
        """
        fs = self.fs
        base_url = self.base_url
        granule_id = self.granule_id

        # Resolve the unknown subfolder in DATASTRIP using glob
        # Probably there is a better method, but this worked for now
        pattern = f"{base_url}/DATASTRIP/*"
        matches = fs.glob(pattern)
        if not matches:
            raise FileNotFoundError(f"No DATASTRIP folder found at pattern: {pattern}")
        if len(matches) > 2:
            raise RuntimeError(f"Multiple DATASTRIP folders found: {matches}")

        datastrip_id = matches[0].split("/")[-1].replace("_$folder$", "")

        urls = [
            f"{base_url}/GRANULE/{granule_id}/MTD_TL.xml",
            f"{base_url}/MTD_MSIL1C.xml",
            f"{base_url}/DATASTRIP/{datastrip_id}/MTD_DS.xml",
            self._detector_mask_url("B03"),
        ]
        sinks = [self.cachestore.path(url.removeprefix(GCP_STRIP_PREFIX)) for url in urls]
        missing = [i for i, sink in enumerate(sinks) if not self.cachestore.exists(sink)]
        if missing:
            fs.get([urls[i] for i in missing], [sinks[i] for i in missing])

        granule_sink, safe_sink, datastrip_sink, detector_band_sink = sinks
        return granule_sink, safe_sink, datastrip_sink, detector_band_sink


def _parse_bands(bands: str | Iterable[str] | None) -> list[str]:
    """Check that the bands are valid and return them in the given order without duplicates."""
    if bands is None:
        return list(DEFAULT_BANDS)

    if isinstance(bands, str):
        bands = (bands,)

    available = {f"B{i:02d}" for i in range(1, 13)} | {"B8A"}
    bands = list(dict.fromkeys(b.upper() for b in bands))  # keep the original order
    if not bands:
        msg = "At least one band must be provided"
        raise ValueError(msg)
    if not set(bands).issubset(available):
        msg = f"Bands must be in {sorted(available)}"
        raise ValueError(msg)
    return bands


def _check_band_resolution(bands: Iterable[str]) -> None:
    """Confirm requested bands have a common horizontal resolution."""
    groups = [
        {"B02", "B03", "B04", "B08"},  # 10 m
        {"B05", "B06", "B07", "B8A", "B11", "B12"},  # 20 m
        {"B01", "B09", "B10"},  # 60 m
    ]
    if not any(set(bands).issubset(group) for group in groups):
        msg = "Bands must have a common horizontal resolution."
        raise ValueError(msg)


def _rescale(
    img: npt.NDArray[np.uint16], safe_meta: str, band: str, processing: str
) -> npt.NDArray[np.uint16] | npt.NDArray[np.floating]:
    """Convert raw values of a band to the processing, with nan where the raw value is 0."""
    out: npt.NDArray[np.uint16] | npt.NDArray[np.floating] = img
    if processing == "reflectance":
        gain, offset = _read_band_reflectance_rescaling(safe_meta, band)
        out = np.where(img == 0, np.nan, (img.astype("float32") + offset) / gain)
    return out


def _bounds_window(
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    bounds: tuple[float, float, float, float] | None,
) -> rasterio.windows.Window:
    """Convert bounds in the image CRS to a rasterio window."""
    if bounds is None:
        return rasterio.windows.Window(0, 0, x.size, y.size)

    x_min, y_min, x_max, y_max = bounds
    rows = np.flatnonzero((y >= y_min) & (y <= y_max))
    cols = np.flatnonzero((x >= x_min) & (x <= x_max))
    if not rows.size or not cols.size:
        msg = f"No pixels of the image are inside bounds {bounds}"
        raise ValueError(msg)

    return rasterio.windows.Window.from_slices(
        rows=(rows[0], rows[-1] + 1), cols=(cols[0], cols[-1] + 1)
    )


def _read(
    path: str,
    granule_meta: str,
    safe_meta: str,
    band: str,
    processing: str,
    bounds: tuple[float, float, float, float] | None,
) -> xr.DataArray:
    """Read imagery data from Sentinel-2 files."""
    x, y = read_image_coordinates(granule_meta, band)
    window = _bounds_window(x, y, bounds)
    rows, cols = window.toslices()
    with rasterio.open(path) as src:
        img = src.read(1, window=window)

    img = _rescale(img, safe_meta, band, processing)

    tree = ElementTree.parse(granule_meta)
    elem = tree.find(".//HORIZONTAL_CS_CODE")
    if elem is None or elem.text is None:
        msg = "Could not find imagery projection in metadata."
        raise ValueError(msg)
    epsg = int(elem.text.split(":")[1])
    crs = pyproj.CRS.from_epsg(epsg)

    da = xr.DataArray(
        data=img,
        coords={"y": y[rows], "x": x[cols]},
        dims=("y", "x"),
        attrs={
            "long_name": f"{band} {processing}",
            "units": "nondim" if processing == "reflectance" else "none",
            "crs": crs,
        },
    )
    da["x"].attrs = {"long_name": "easting", "units": "m"}
    da["y"].attrs = {"long_name": "northing", "units": "m"}
    return da


def _read_band_reflectance_rescaling(meta: str, band: str) -> tuple[float, float]:
    """Read reflectance rescaling factors from metadata file.

    See https://sentiwiki.copernicus.eu/web/s2-processing#S2Processing-TOAReflectanceComputation
    and https://scihub.copernicus.eu/news/News00931.
    """
    # Find quantization gain (present in all files)
    tree = ElementTree.parse(meta)
    elem = tree.find(".//QUANTIFICATION_VALUE")
    if elem is None or elem.text is None:
        msg = "Could not find reflectance quantization gain."
        raise ValueError(msg)
    gain = float(elem.text)

    # See if offset (used in recently processed files) is present
    elems = tree.findall(".//RADIO_ADD_OFFSET")

    # If not, set offset to 0
    if len(elems) == 0:
        return gain, 0.0

    # Otherwise, search for offset with correct band ID
    band_id = _band_id(band)
    for elem in elems:
        if int(elem.attrib["band_id"]) == band_id and elem.text is not None:
            offset = float(elem.text)
            return gain, offset

    msg = f"Could not find reflectance offset for band {band} (band ID {band_id})"
    raise ValueError(msg)


def extract_sentinel_visualization(
    ds: xr.Dataset, color_scheme: str = "true"
) -> tuple[npt.NDArray[np.float32], pyproj.CRS, tuple[float, float, float, float]]:
    """Extract artifacts for visualizing Sentinel data with the given color scheme.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset of Sentinel data as returned by :meth:`Sentinel.get`.
    color_scheme : str, optional
        Color scheme to use for visualization. The true color scheme
        (`"true"`, the only option currently implemented) requires bands B02, B03, and B04.

    Returns
    -------
    rgb : npt.NDArray[np.float32]
        3D RGB array of shape ``(height, width, 3)``.
    src_crs : pyproj.CRS
        Imagery projection
    src_extent : tuple[float, float, float, float]
        Imagery extent in projected coordinates
    """

    if color_scheme == "true":
        rgb, src_crs = to_true_color(ds)
    else:
        raise ValueError(f"Color scheme must be 'true', not '{color_scheme}'")

    x = ds["x"].values
    y = ds["y"].values
    src_extent = x.min(), x.max(), y.min(), y.max()

    return rgb, src_crs, src_extent


def to_true_color(ds: xr.Dataset) -> tuple[np.ndarray, pyproj.CRS]:
    """Compute 3d RGB array for the true color scheme.

    Parameters
    ----------
    ds : xr.Dataset
        DataArray of Sentinel data with bands B02, B03, and B04.

    Returns
    -------
    np.ndarray
        3d RGB array with true color scheme.

    src_crs : pyproj.CRS
        Imagery projection
    """
    red = ds["B04"]
    green = ds["B03"]
    blue = ds["B02"]

    crs = red.attrs["crs"]
    if not (crs.equals(green.attrs["crs"]) and crs.equals(blue.attrs["crs"])):
        msg = "Bands B02, B03, and B04 do not share a common projection."
        raise ValueError(msg)

    img = np.dstack(
        [equalize(normalize(band.values), clip_limit=0.03) for band in (red, green, blue)]
    )

    return img, crs
