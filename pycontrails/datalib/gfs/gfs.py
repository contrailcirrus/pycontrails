"""GFS Data Access.

References
----------
- `NOAA GFS <https://registry.opendata.aws/noaa-gfs-bdp-pds/>`_
- `Documentation <https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast>`_
- `Parameter sets <https://www.nco.ncep.noaa.gov/pmb/products/gfs/>`_
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
import pathlib
import warnings
from datetime import datetime
from typing import TYPE_CHECKING, Any, override

import numpy as np
import pandas as pd
import xarray as xr

import pycontrails
from pycontrails.core import cache, met
from pycontrails.datalib._met_utils import metsource
from pycontrails.datalib.gfs.variables import (
    PRESSURE_LEVEL_VARIABLES,
    SURFACE_VARIABLES,
    TOAUpwardLongwaveRadiation,
    TOAUpwardShortwaveRadiation,
    Visibility,
)
from pycontrails.utils import dependencies, temp
from pycontrails.utils.types import DatetimeLike

if TYPE_CHECKING:
    import collections.abc

    import s3fs

logger = logging.getLogger(__name__)

#: Default GFS AWS bucket
GFS_FORECAST_BUCKET = "noaa-gfs-bdp-pds"

#: Name of each variable in the ``.idx`` file
_IDX_NAMES = {
    "t": "TMP",
    "q": "SPFH",
    "r": "RH",
    "gh": "HGT",
    "u": "UGRD",
    "v": "VGRD",
    "w": "VVEL",
    "icmr": "ICMR",
    "tcc": "TCDC",
    "sp": "PRES",
    "vis": "VIS",
    "suswrf": "USWRF",
    "sulwrf": "ULWRF",
}

#: Level in the ``.idx`` file for each single-level type
_IDX_LEVELS: dict[str | None, str] = {"surface": "surface", "nominalTop": "top of atmosphere"}

#: Number of timesteps downloaded concurrently
_MAX_WORKERS = 4


class GFSForecast(metsource.MetDataSource):
    """GFS Forecast data access.

    Parameters
    ----------
    time : `metsource.TimeInput`
        The time range for data retrieval, either a single datetime or (start, end) datetime range.
        Input must be a single datetime-like or tuple of datetime-like (datetime,
        :class:`pandas.Timestamp`, :class:`numpy.datetime64`)
        specifying the (start, end) of the date range, inclusive.
        All times will be downloaded for a single forecast model run nearest to the start time
        (see :attr:`forecast_time`)
        If None, ``paths`` must be defined and all time coordinates will be loaded from files.
    variables : `metsource.VariableInput`
        Variable name (i.e. "temperature", ["temperature, relative_humidity"])
        See :attr:`pressure_level_variables` for the list of available variables.
    pressure_levels : `metsource.PressureLevelInput`, optional
        Pressure levels for data, in hPa (mbar)
        Set to [-1] for to download surface level parameters.
        Defaults to [-1].
    paths : str | list[str] | pathlib.Path | list[pathlib.Path] | None, optional
        Path to files to load manually.
        Can include glob patterns to load specific files.
        Defaults to None, which looks for files in the :attr:`cachestore` or GFS AWS bucket.
    grid : float, optional
        Specify latitude/longitude grid spacing in data.
        Defaults to 0.25.
    forecast_time : `DatetimeLike`, optional
        Specify forecast run by runtime. If None (default), the forecast time
        is set to the 6 hour floor of the first timestep.
    cachestore : :class:`~pycontrails.core.cache.CacheStore` | None, optional
        Cache data store for staging data files.
        Defaults to :class:`~pycontrails.core.cache.DiskCacheStore`.
        If None, cachestore is turned off.
    show_progress : bool, optional
        Show progress when downloading files from GFS AWS Bucket.
        Defaults to False
    cache_download: bool, optional
        If True, download and cache full grib files rather than storing them in a temporary file.
        If False, download only the grib messages for the requested variables and levels.
        By default, False.

    Examples
    --------
    >>> from datetime import datetime
    >>> from pycontrails.datalib.gfs import GFSForecast

    >>> # Store data files to local disk (default behavior)
    >>> times = ("2022-03-22 00:00:00", "2022-03-22 03:00:00")
    >>> gfs = GFSForecast(times, variables="air_temperature", pressure_levels=[300, 250])
    >>> gfs
    GFSForecast
        Timesteps: ['2022-03-22 00', '2022-03-22 01', '2022-03-22 02', '2022-03-22 03']
        Variables: ['t']
        Pressure levels: [250, 300]
        Grid: 0.25
        Forecast time: 2022-03-22 00:00:00

    >>> gfs = GFSForecast(times, variables="air_temperature", pressure_levels=[300, 250], grid=0.5)
    >>> gfs
    GFSForecast
        Timesteps: ['2022-03-22 00', '2022-03-22 03']
        Variables: ['t']
        Pressure levels: [250, 300]
        Grid: 0.5
        Forecast time: 2022-03-22 00:00:00

    Notes
    -----
    - `NOAA GFS <https://registry.opendata.aws/noaa-gfs-bdp-pds/>`_
    - `Documentation <https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast>`_
    - `Parameter sets <https://www.nco.ncep.noaa.gov/pmb/products/gfs/>`_
    - `GFS Documentation <https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs/documentation.php>`_
    """

    __slots__ = ("cache_download", "cachestore", "forecast_time", "fs", "grid", "show_progress")

    #: s3fs filesystem for anonymous access to GFS bucket
    fs: s3fs.S3FileSystem | None

    #: Lat / Lon grid spacing. One of [0.25, 0.5, 1]
    grid: float

    #: Show progress bar when downloading files from AWS
    show_progress: bool

    #: Base time of the previous GFS forecast based on input times
    forecast_time: datetime

    __marker = object()

    def __init__(
        self,
        time: metsource.TimeInput | None,
        variables: metsource.VariableInput,
        pressure_levels: metsource.PressureLevelInput = -1,
        paths: str | list[str] | pathlib.Path | list[pathlib.Path] | None = None,
        grid: float = 0.25,
        forecast_time: DatetimeLike | None = None,
        cachestore: cache.CacheStore | None = __marker,  # type: ignore[assignment]
        show_progress: bool = False,
        cache_download: bool = False,
    ) -> None:
        # inputs
        self.paths = paths
        if cachestore is self.__marker:
            cachestore = cache.DiskCacheStore()
        self.cachestore = cachestore
        self.show_progress = show_progress
        self.cache_download = cache_download

        if time is None and paths is None:
            raise ValueError("Time input is required when paths is None")

        # Forecast is available hourly for 0.25 degree grid,
        # 3 hourly for 0.5 and 1 degree grid
        # https://www.nco.ncep.noaa.gov/pmb/products/gfs/
        freq = "1h" if grid == 0.25 else "3h"
        self.timesteps = metsource.parse_timesteps(time, freq=freq)

        self.pressure_levels = metsource.parse_pressure_levels(
            pressure_levels, self.supported_pressure_levels
        )
        self.variables = metsource.parse_variables(variables, self.supported_variables)
        self.grid = metsource.parse_grid(grid, (0.25, 0.5, 1))

        # s3 filesystem (created on first download)
        self.fs = None

        # set specific forecast time if requested, otherwise compute from timesteps
        if forecast_time is not None:
            forecast_time_pd = pd.to_datetime(forecast_time)
            if forecast_time_pd.hour % 6:
                raise ValueError("Forecast hour must be on one of 00, 06, 12, 18")

            self.forecast_time = metsource.round_hour(forecast_time_pd.to_pydatetime(), 6)

        # if no specific forecast is requested, set the forecast time using timesteps
        else:
            # round first element to the nearest 6 hour time (00, 06, 12, 18 UTC) for forecast_time
            self.forecast_time = metsource.round_hour(self.timesteps[0], 6)

    def __repr__(self) -> str:
        base = super().__repr__()
        return f"{base}\n\tForecast time: {self.forecast_time}"

    @property
    def supported_pressure_levels(self) -> list[int]:
        """Get pressure levels available.

        Returns
        -------
        list[int]
            List of integer pressure level values
        """
        return [
            1000,
            975,
            950,
            925,
            900,
            850,
            800,
            750,
            700,
            650,
            600,
            550,
            500,
            450,
            400,
            350,
            300,
            250,
            200,
            150,
            100,
            70,
            50,
            40,
            30,
            20,
            15,
            10,
            7,
            5,
            3,
            2,
            1,
            -1,
        ]

    @property
    def pressure_level_variables(self) -> list[met.MetVariable]:
        """GFS pressure level parameters.

        Returns
        -------
        list[MetVariable] | None
            List of MetVariable available in datasource
        """
        return PRESSURE_LEVEL_VARIABLES

    @property
    def single_level_variables(self) -> list[met.MetVariable]:
        """GFS surface level parameters.

        Returns
        -------
        list[MetVariable] | None
            List of MetVariable available in datasource
        """
        return SURFACE_VARIABLES

    @property
    def hash(self) -> str:
        """Generate a unique hash for this datasource.

        Returns
        -------
        str
            Unique hash for met instance (sha1)
        """
        hashstr = (
            f"{self.__class__.__name__}{self.timesteps}{self.variable_shortnames}"
            f"{self.pressure_levels}{self.grid}{self.forecast_time}"
        )
        return hashlib.sha1(bytes(hashstr, "utf-8")).hexdigest()

    @property
    def _grid_string(self) -> str:
        """Return filename string for grid spacing."""
        if self.grid == 0.25:
            return "0p25"
        if self.grid == 0.5:
            return "0p50"
        if self.grid == 1.0:
            return "1p00"
        raise ValueError(f"Unsupported grid spacing {self.grid}. Must be one of 0.25, 0.5, or 1.0.")

    @property
    def forecast_path(self) -> str:
        """Construct forecast path in bucket for :attr:`forecast_time`.

        String template:

            GFS_FORECAST_BUCKET/gfs.YYYYMMDD/HH/atmos/{filename}",

        Returns
        -------
        str
            Bucket prefix for forecast files.
        """
        datestr = self.forecast_time.strftime("%Y%m%d")
        forecast_hour = str(self.forecast_time.hour).zfill(2)
        return f"gfs.{datestr}/{forecast_hour}/atmos"

    def filename(self, t: datetime) -> str:
        """Construct grib filename to retrieve from GFS bucket.

        String template:

            gfs.tCCz.pgrb2.GGGG.fFFF

        - ``CC`` is the model cycle runtime (i.e. 00, 06, 12, 18)
        - ``GGGG`` is the grid spacing
        - ``FFF`` is the forecast hour of product from 000 - 384

        Parameters
        ----------
        t : datetime
            Timestep to download

        Returns
        -------
        str
            Forecast filenames to retrieve from GFS bucket.

        References
        ----------
        - https://www.nco.ncep.noaa.gov/pmb/products/gfs/
        """
        step = pd.Timedelta(t - self.forecast_time) // pd.Timedelta(1, "h")
        step_hour = str(step).zfill(3)
        forecast_hour = str(self.forecast_time.hour).zfill(2)
        return f"gfs.t{forecast_hour}z.pgrb2.{self._grid_string}.f{step_hour}"

    @override
    def create_cachepath(self, t: datetime) -> str:
        if self.cachestore is None:
            raise ValueError("self.cachestore attribute must be defined to create cache path")

        # get forecast_time and step for specific file
        datestr = self.forecast_time.strftime("%Y%m%d-%H")

        # get step relative to forecast forecast_time
        step = pd.Timedelta(t - self.forecast_time) // pd.Timedelta(1, "h")

        # single level or pressure level
        suffix = f"gfs{'sl' if self.pressure_levels == [-1] else 'pl'}{self.grid}"

        # return cache path
        return self.cachestore.path(f"{datestr}-{step}-{suffix}.nc")

    @override
    def download_dataset(self, times: list[datetime]) -> None:
        # get step relative to forecast forecast_time
        logger.debug(
            f"Downloading GFS forecast for forecast time {self.forecast_time} and timesteps {times}"
        )

        # Download grib files for several steps concurrently
        with concurrent.futures.ThreadPoolExecutor(max_workers=_MAX_WORKERS) as executor:
            targets = executor.map(self._download_grib, times)
            if self.show_progress:
                targets = _progress(targets, total=len(times))  # type: ignore[assignment]
            for t, target in zip(times, targets, strict=True):
                self._convert_grib(t, target)

    @override
    def cache_dataset(self, dataset: xr.Dataset) -> None:
        # if self.cachestore is None:
        #     LOG.debug("Cache is turned off, skipping")
        #     return

        raise NotImplementedError("GFS caching only implemented with download")

    @override
    def open_metdataset(
        self,
        dataset: xr.Dataset | None = None,
        xr_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> met.MetDataset:
        xr_kwargs = xr_kwargs or {}

        #  short-circuit file paths if provided
        if dataset is not None:
            raise NotImplementedError("GFS data source does not support passing local dataset")

        if self.paths is not None:
            raise NotImplementedError("GFS data source does not support passing local paths")

            # TODO: This should work but i have type issues

            # if isinstance(self.paths, (str, pathlib.Path)):
            #     self.paths: list[str] | list[pathlib.Path] = [self.paths]

            # for (filepath, t) in zip(self.paths, self.timesteps):
            #     self._open_gfs_dataset(filepath, t)

        # load from cache or download
        if self.cachestore is None:
            raise ValueError("Cachestore is required to download data")

        # confirm files are downloaded any remote (AWS, of Cache)
        self.download(**xr_kwargs)

        # ensure all files are guaranteed to be available locally here
        # this would download a file from a remote (e.g. GCP) cache
        disk_cachepaths = [self.cachestore.get(f) for f in self._cachepaths]

        # run MetDataset constructor
        ds = self.open_dataset(disk_cachepaths, **xr_kwargs)

        # If any files are already cached, they will not have the version attached
        ds.attrs.setdefault("pycontrails_version", pycontrails.__version__)

        # run the same GFS-specific processing on the dataset
        return self._process_dataset(ds, **kwargs)

    @override
    def set_metadata(self, ds: xr.Dataset | met.MetDataset) -> None:
        ds.attrs.update(
            provider="NCEP",
            dataset="GFS",
            product="forecast",
        )

    def _download_grib(self, t: datetime) -> str:
        """Download the GRIB file for forecast time and step and return its local path.

        If :attr:`cache_download` is False, the file is a temp file that
        :meth:`_convert_grib` removes.

        Parameters
        ----------
        t : datetime
            Timestep to download

        Notes
        -----
        - ``f000``:
          https://www.nco.ncep.noaa.gov/pmb/products/gfs/gfs.t00z.pgrb2.0p25.f000.shtml
        - ``f000 - f384``:
          https://www.nco.ncep.noaa.gov/pmb/products/gfs/gfs.t00z.pgrb2.0p25.f003.shtml
        """
        if self.cachestore is None:
            raise ValueError("Cachestore is required to download data")

        # construct filenames for each file
        filename = self.filename(t)
        aws_key = f"{self.forecast_path}/{filename}"

        if self.cache_download:
            target = self.cachestore.path(aws_key.replace("/", "-"))
            if self.cachestore.exists(target):
                return target
        else:
            target = temp.temp_filename()

        logger.debug(f"Downloading GFS file {filename} from AWS bucket to {target}")
        self._make_download(aws_key, target)
        return target

    def _convert_grib(self, t: datetime, target: str) -> None:
        """Convert the GRIB file ``target`` for step ``t`` to a netCDF file in the cache.

        Overwrites files if they already exists.
        """
        try:
            ds = self._open_gfs_dataset(target, t)

            cache_path = self.create_cachepath(t)
            if os.path.exists(cache_path):
                os.remove(cache_path)
            ds.to_netcdf(cache_path)
        finally:
            if not self.cache_download:
                temp.remove_tempfile(target)

    def _grib_messages(self) -> set[tuple[str, str]]:
        """Return the name and level, as in the ``.idx`` file, of each GRIB message to download."""
        variables = list(self.variables)  # copy because we append below
        if TOAUpwardShortwaveRadiation in variables or TOAUpwardLongwaveRadiation in variables:
            # Visibility replaces radiation in the 0th step (see _open_gfs_dataset)
            variables.append(Visibility)

        messages: set[tuple[str, str]] = set()
        for variable in variables:
            name = _IDX_NAMES[variable.short_name]
            if variable.level_type == "isobaricInhPa":
                messages.update((name, f"{level} mb") for level in self.pressure_levels)
            else:
                messages.add((name, _IDX_LEVELS[variable.level_type]))
        return messages

    def _make_download(self, aws_key: str, target: str) -> None:
        """Download a GRIB file using s3fs.

        If :attr:`cache_download` is True, download the full file. Otherwise download only
        the GRIB messages for the requested variables and levels.

        Parameters
        ----------
        aws_key : str
            Key under GFS bucket forecast path.
        target : str
            Local filename to write.
        """
        # Lazily import s3fs and create filesystem if needed
        if self.fs is None:
            try:
                import s3fs
            except ModuleNotFoundError as exc:
                dependencies.raise_module_not_found_error(
                    name="GFSForecast class",
                    package_name="s3fs",
                    module_not_found_error=exc,
                    pycontrails_optional_package="gfs",
                )
            self.fs = s3fs.S3FileSystem(anon=True)

        s3_path = f"s3://{GFS_FORECAST_BUCKET}/{aws_key}"
        if self.cache_download:
            self.fs.get(s3_path, target)
            return

        index = self.fs.cat_file(f"{s3_path}.idx").decode()
        messages = self._grib_messages()

        # Each line is "number:offset:date:name:level:step:"
        lines = [line.split(":") for line in index.splitlines()]
        offsets = [int(fields[1]) for fields in lines]
        starts: list[int] = []
        ends: list[int | None] = []
        for i, fields in enumerate(lines):
            if (fields[3], fields[4]) not in messages:
                continue
            end = offsets[i + 1] if i + 1 < len(offsets) else None
            if ends and ends[-1] == offsets[i]:
                ends[-1] = end
            else:
                starts.append(offsets[i])
                ends.append(end)

        paths = [s3_path] * len(starts)
        parts = self.fs.cat_ranges(paths, starts, ends)
        with open(target, "wb") as f:
            for part in parts:
                if isinstance(part, Exception):
                    raise part
                f.write(part)

    def _open_gfs_dataset(self, filepath: str | pathlib.Path, t: datetime) -> xr.Dataset:
        """Open GFS grib file for one forecast timestep.

        Parameters
        ----------
        filepath : str | pathlib.Path
            Path to GFS forecast file
        t : datetime
            Timestep corresponding with GFS forecast

        Returns
        -------
        xr.Dataset
            GFS dataset
        """
        # translate into netcdf from grib
        logger.debug(f"Translating {filepath} for timestep {t!s} into netcdf")

        # get step for timestep
        step = pd.Timedelta(t - self.forecast_time) // pd.Timedelta(1, "h")

        # open file for each variable short name individually
        da_dict = {}
        for variable in self.variables:
            # Radiation data is not available in the 0th step
            is_radiation_step_zero = step == 0 and variable in (
                TOAUpwardShortwaveRadiation,
                TOAUpwardLongwaveRadiation,
            )

            if is_radiation_step_zero:
                warnings.warn(
                    "Radiation data is not provided for the 0th step in GFS. "
                    "Setting to np.nan using Visibility variable"
                )
                v = Visibility
            else:
                v = variable

            try:
                da = xr.open_dataarray(
                    filepath,
                    filter_by_keys={"typeOfLevel": v.level_type, "shortName": v.short_name},
                    engine="cfgrib",
                )
            except ValueError as exc:
                # To debug this situation, you can use:
                # import cfgrib
                # cfgrib.open_datasets(filepath)
                msg = f"Variable {v.short_name} not found in {filepath}"
                raise ValueError(msg) from exc

            if is_radiation_step_zero:
                da = xr.full_like(da, np.nan)  # set all radiation data to np.nan in the 0th step
            da_dict[variable.short_name] = da

        ds = xr.Dataset(da_dict)

        # for pressure levels, need to rename "level" field and downselect
        if self.pressure_levels != [-1]:
            ds = ds.rename({"isobaricInhPa": "level"})
            ds = ds.sel(level=self.pressure_levels)

        # for single level, and singular pressure levels, add the level dimension
        if len(self.pressure_levels) == 1:
            ds = ds.expand_dims({"level": self.pressure_levels})

        # rename fields and swap time dimension for step
        ds = ds.rename({"time": "forecast_time"})
        ds = ds.rename({"valid_time": "time"})
        ds = ds.expand_dims("time")

        # drop step/number
        return ds.drop_vars(["step", "nominalTop", "surface"], errors="ignore")

    def _process_dataset(self, ds: xr.Dataset, **kwargs: Any) -> met.MetDataset:
        """Process the :class:`~xarray.Dataset` opened from cache or local files.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset loaded from netcdf cache files or input paths.
        **kwargs : Any
            Keyword arguments passed through directly into :class:`~pycontrails.MetDataset`
            constructor.

        Returns
        -------
        MetDataset
        """

        # downselect dataset if only a subset of times, pressure levels, or variables are requested
        ds = ds[self.variable_shortnames]

        if self.timesteps:
            ds = ds.sel(time=self.timesteps)
        else:
            # set timesteps from dataset "time" coordinates
            # np.datetime64 doesn't covert to list[datetime] unless its unit is us
            self.timesteps = ds["time"].values.astype("datetime64[us]").tolist()

        # if "level" is not in dims and
        # length of the requested pressure levels is 1
        # expand the dims with this level
        if "level" not in ds.dims and len(self.pressure_levels) == 1:
            ds = ds.expand_dims({"level": self.pressure_levels})

        else:
            ds = ds.sel(level=self.pressure_levels)

        # harmonize variable names
        ds = met.standardize_variables(ds, self.variables)

        kwargs.setdefault("cachestore", self.cachestore)

        self.set_metadata(ds)
        return met.MetDataset(ds, **kwargs)


def _progress[T](iterable: collections.abc.Iterable[T], total: int) -> collections.abc.Iterable[T]:
    """Wrap ``iterable`` in a tqdm progress bar."""
    try:
        from tqdm import tqdm
    except ModuleNotFoundError as e:
        dependencies.raise_module_not_found_error(
            name="GFSForecast class",
            package_name="tqdm",
            module_not_found_error=e,
            pycontrails_optional_package="gfs",
        )

    return tqdm(iterable, total=total, desc="GFS timesteps")
