"""Tests for the GRUAN datalib module using the live GRUAN file archive."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest
import xarray as xr

import pycontrails.datalib.gruan
from pycontrails import DiskCacheStore
from pycontrails.datalib.gruan import GRUAN, extract_gruan_time

requires_account = pytest.mark.skipif(
    not (os.environ.get("GRUAN_USERNAME") and os.environ.get("GRUAN_PASSWORD")),
    reason="set GRUAN_USERNAME and GRUAN_PASSWORD to run tests that log in to gruan.org",
)


@pytest.mark.network
def test_available_sites_live() -> None:
    """Test live retrieval of available sites."""
    products_sites = GRUAN.available_sites()
    assert set(products_sites) == set(pycontrails.datalib.gruan.PRODUCT_PAGES)
    assert "LIN" in products_sites["RS92-GDP.2"]
    assert all(sites for sites in products_sites.values())


@pytest.fixture(scope="module")
def gruan() -> GRUAN:
    """Create a GRUAN instance for testing.

    The module scope aims to avoid logging in to the GRUAN website for each test.
    """
    return GRUAN(product="RS92-GDP.2", site="LIN", cachestore=None)


@pytest.fixture()
def cachestore() -> Generator[DiskCacheStore]:
    cache = DiskCacheStore("test_gruan", allow_clear=True)
    assert cache.listdir() == []

    try:
        yield cache
    finally:
        cache.clear()


def test_gruan_repr(gruan: GRUAN) -> None:
    """Test GRUAN __repr__."""
    repr_str = repr(gruan)
    assert repr_str == "GRUAN(product='RS92-GDP.2', site='LIN')"


@pytest.mark.network
def test_years(gruan: GRUAN) -> None:
    """Test available years retrieval."""
    years = gruan.years()
    # For this site/product, data is available 2004-2024
    assert years == list(range(2004, 2025))


@pytest.mark.network
def test_years_combines_systems(gruan: GRUAN) -> None:
    """Test that a site with several measurement systems lists all of them."""
    bar = GRUAN(product="RS92-GDP.2", site="BAR", cachestore=None)
    bar._archive = gruan._archive  # reuse the cached listings
    assert bar._system_folders() == [
        "products/RS92-GDP.2/BAR-RS-01",
        "products/RS92-GDP.2/BAR-RS-02",
    ]


@pytest.mark.network
def test_list_files_and_extract_time(gruan: GRUAN) -> None:
    """Test listing files for a given year."""
    files = gruan.list_files(2020)
    assert isinstance(files, list)
    assert all(isinstance(f, str) for f in files)
    assert len(files) == 8  # only 8 files for LIN in 2020

    for file in files:
        t, version = extract_gruan_time(file)
        assert t.year == 2020
        assert version == 1


@pytest.mark.network
def test_list_files_latest_version(gruan: GRUAN) -> None:
    """Test that superseded data versions are not listed."""
    files = gruan.list_files(2016)
    assert "LIN-RS-01_2_RS92-GDP_002_20160101T060000_1-000-002.nc" in files
    assert "LIN-RS-01_2_RS92-GDP_002_20160101T060000_1-000-001.nc" not in files

    # Two sondes on one balloon differ in the middle part (000 vs 002) of the name, both listed
    assert "LIN-RS-01_2_RS92-GDP_002_20160603T120000_1-000-002.nc" in files
    assert "LIN-RS-01_2_RS92-GDP_002_20160603T120000_1-002-002.nc" in files


@pytest.mark.network
def test_list_files_unknown_year(gruan: GRUAN) -> None:
    """Test listing files for a year without data."""
    with pytest.raises(ValueError, match="No data available for year 1999"):
        gruan.list_files(1999)


@pytest.mark.network
def test_list_files_all_years() -> None:
    """Test listing files for all years."""
    # A product and site with few years to keep the test slightly fast
    ims = GRUAN(product="IMS-100-GDP.2", site="LIN", cachestore=None)
    years = ims.years()
    assert len(years) > 1

    files = ims.list_files()
    per_year = sorted(file for year in years for file in ims.list_files(year))
    assert files == per_year


@pytest.mark.network
@requires_account
def test_get_with_cache_live(gruan: GRUAN, cachestore: DiskCacheStore) -> None:
    """Test cached retrieval using the live file archive."""
    try:
        gruan.cachestore = cachestore  # mutate instance for testing

        file = "LIN-RS-01_2_RS92-GDP_002_20210125T132400_1-000-001.nc"  # known file

        assert cachestore.listdir() == []
        ds1 = gruan.get(file)
        assert isinstance(ds1, xr.Dataset)
        for var in ds1.data_vars:
            assert not ds1[var]._in_memory  # everything lazy

        assert cachestore.listdir() == [file]
        ds2 = gruan.get(file)
        assert ds1.equals(ds2)

    finally:
        gruan.cachestore = None  # restore


@pytest.mark.network
@requires_account
def test_get_with_no_cache_live(gruan: GRUAN) -> None:
    """Test uncached retrieval using the live file archive."""
    assert gruan.cachestore is None

    file = "LIN-RS-01_2_RS92-GDP_002_20210125T132400_1-000-001.nc"  # known file

    ds = gruan.get(file)
    for var in ds.data_vars:
        assert ds[var]._in_memory, var  # everything is in memory


def test_paths(gruan: GRUAN) -> None:
    """Test base path properties formatting."""
    file = "LIN-RS-01_2_RS92-GDP_002_20210125T132400_1-000-001.nc"
    assert gruan.base_path_product == "products/RS92-GDP.2"
    assert gruan._archive_path(file) == f"products/RS92-GDP.2/LIN-RS-01/2021/{file}"


def test_gruan_unknown_product() -> None:
    """Test GRUAN with unknown product."""
    with pytest.raises(ValueError, match="Unknown GRUAN product"):
        GRUAN(product="UNKNOWN", site="LIN")


@pytest.mark.network
def test_gruan_unknown_site(gruan: GRUAN) -> None:
    """Test GRUAN with unknown site."""
    xxx = GRUAN(product="RS92-GDP.2", site="XXX", cachestore=None)
    xxx._archive = gruan._archive  # reuse the cached listings
    with pytest.raises(ValueError, match="Unknown GRUAN site"):
        xxx.years()
