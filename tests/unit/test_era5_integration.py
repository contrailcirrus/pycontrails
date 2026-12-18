"""End-to-end tests that download a small amount of ERA5 data from the Copernicus CDS."""

from __future__ import annotations

import pathlib

import pytest

import tests
from pycontrails.core import cache, met
from pycontrails.datalib import ecmwf

requires_cds = pytest.mark.skipif(
    not (tests.CDSAPI_URL and tests.CDSAPI_KEY),
    reason="set CDSAPI_URL and CDSAPI_KEY to run tests that download from the CDS",
)

TIME = "2022-03-01T00"


def _check(mds: met.MetDataset, standard_name: str) -> None:
    """Check that ``mds`` holds one finite variable on one level at one time on a 1 degree grid."""
    assert isinstance(mds, met.MetDataset)
    da = mds.data[standard_name]
    assert da.sizes == {"longitude": 360, "latitude": 181, "level": 1, "time": 1}
    assert da.notnull().all()


@pytest.mark.network
@requires_cds
@pytest.mark.parametrize(
    ("variable", "level"),
    [("t", 250), ("tsr", -1)],
    ids=["pressure_levels", "single_levels"],
)
def test_era5(tmp_path: pathlib.Path, variable: str, level: int) -> None:
    """Download one ERA5 variable on one level for one hour."""
    era5 = ecmwf.ERA5(
        time=TIME,
        variables=variable,
        pressure_levels=level,
        grid=1,
        cachestore=cache.DiskCacheStore(cache_dir=tmp_path),
        url=tests.CDSAPI_URL,
        key=tests.CDSAPI_KEY,
    )
    mds = era5.open_metdataset()
    standard_name = "air_temperature" if variable == "t" else "top_net_solar_radiation"
    _check(mds, standard_name)


@pytest.mark.network
@requires_cds
def test_era5_model_level(tmp_path: pathlib.Path) -> None:
    """Download temperature on model levels for one hour."""
    era5ml = ecmwf.ERA5ModelLevel(
        time=TIME,
        variables="t",
        pressure_levels=250,
        grid=1,
        model_levels=list(range(74, 86)),
        cachestore=cache.DiskCacheStore(cache_dir=tmp_path),
        url=tests.CDSAPI_URL,
        key=tests.CDSAPI_KEY,
    )
    mds = era5ml.open_metdataset()
    _check(mds, "air_temperature")
