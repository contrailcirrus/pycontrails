"""Support for accessing `GRUAN <https://www.gruan.org/>`_ data from the GRUAN file archive."""

import concurrent.futures
import datetime
import html.parser
import http.cookiejar
import os
import re
import tempfile
import urllib.parse
import urllib.request

import xarray as xr

from pycontrails.core import cache

#: GRUAN website
BASE_URL = "https://www.gruan.org"

#: File archive page for each GRUAN product
PRODUCT_PAGES = {
    "IMS-100-GDP.2": "/data/file-archive/ims-100-gdp2-at-lc",
    "RS-11G-GDP.1": "/data/file-archive/rs-11g-gdp1-at-lc",
    "RS41-EDT.1": "/data/file-archive/rs41-edt1-at-lc",
    "RS41-GDP.1": "/data/file-archive/rs41-gdp1-at-lc",
    "RS92-EDT.1": "/data/file-archive/rs92-edt1-at-lc",
    "RS92-GDP.2": "/data/file-archive/rs92-gdp2-at-lc",
}

#: File name after the file icon in a folder listing, with or without a download link around it
_FILE_NAME = re.compile(r'<i class="far fa-file me-1"></i>\s*([^\s<]+)')


def extract_gruan_time(filename: str) -> tuple[datetime.datetime, int]:
    """Extract launch time and revision number from a GRUAN filename.

    Parameters
    ----------
    filename : str
        GRUAN filename, e.g. "LIN-RS-01_2_RS92-GDP_002_20210125T132400_1-000-001.nc"

    Returns
    -------
    tuple[datetime.datetime, int]
        Launch time as a datetime object and revision number as an integer.
    """
    parts = filename.split("_")
    if len(parts) != 6:
        raise ValueError(f"Unexpected filename format: {filename}")
    time_part = parts[4]
    try:
        time = datetime.datetime.strptime(time_part, "%Y%m%dT%H%M%S")
    except ValueError as e:
        raise ValueError(f"Unexpected time segment: {time_part}") from e

    revision_part = parts[5].removesuffix(".nc")
    if not revision_part[-3:].isdigit():
        raise ValueError(f"Unexpected revision segment: {revision_part}")
    revision = int(revision_part[-3:])

    return time, revision


def _tags(content: bytes) -> list[tuple[str, dict[str, str]]]:
    """Return the start tags of an HTML document by monkey patching HTMLParser."""
    tags: list[tuple[str, dict[str, str]]] = []
    parser = html.parser.HTMLParser()
    parser.handle_starttag = lambda tag, attrs: tags.append((tag, dict(attrs)))  # type: ignore
    parser.feed(content.decode())
    return tags


class _FileArchive:
    """List and download files in the GRUAN file archive for one product."""

    def __init__(self, page: str, username: str | None, password: str | None) -> None:
        self.page = page
        self.username = username
        self.password = password

        self._cookies = http.cookiejar.CookieJar()
        handler = urllib.request.HTTPCookieProcessor(self._cookies)
        self._opener = urllib.request.build_opener(handler)
        self._logged_in = False
        self._dirload: dict[str, str] | None = None
        self._listings: dict[str, bytes] = {}

    def _request(self, url: str, data: dict[str, str] | None = None) -> bytes:
        """Send a GET request, or a POST request if ``data`` is given, and return the body."""
        body = None if data is None else urllib.parse.urlencode(data).encode()
        url = urllib.parse.urljoin(BASE_URL, url)
        with self._opener.open(url, body, timeout=60) as response:
            return response.read()

    def _login(self) -> None:
        """Log in to the GRUAN website, unless already logged in."""
        if self._logged_in:
            return
        self._cookies.clear()
        tags = _tags(self._request("/user/login"))
        token = next((a["value"] for _, a in tags if a.get("name") == "__RequestToken"), None)
        if token is None:
            raise RuntimeError("No __RequestToken on the GRUAN login page.")
        data = {
            "user": self.username or "",
            "pass": self.password or "",
            "logintype": "login",
            "__RequestToken": token,
        }
        self._request("/user/login", data)
        if not any(cookie.name == "fe_typo_user" for cookie in self._cookies):
            raise PermissionError(
                "GRUAN login failed. Pass username and password, or set GRUAN_USERNAME "
                "and GRUAN_PASSWORD."
            )
        self._logged_in = True
        # Listings fetched before logging in have no download links
        self._listings.clear()

    def listing(self, path: str) -> bytes:
        """Return the HTML listing of the archive folder ``path``.

        Download links to the files appear only when logged in.
        """
        if self._dirload is None:
            # The product page links to the folders of the product's measurement systems
            page = self._request(self.page)
            systems = [a for _, a in _tags(page) if "data-dir" in a]
            if not systems:
                raise RuntimeError(f"No GRUAN file archive at {self.page}")
            self._dirload = systems[0]
            product = systems[0]["data-dir"].rsplit("/", 1)[0]
            self._listings[product] = page
        if path not in self._listings:
            data = {"dir": path, "currentRecord": self._dirload["data-uid"]}
            self._listings[path] = self._request(self._dirload["href"], data)
        return self._listings[path]

    def folders(self, path: str) -> list[str]:
        """Return the paths of the subfolders of the archive folder ``path``."""
        prefix = f"{path}/"
        listing = self.listing(path)
        tags = _tags(listing)
        return [a["data-dir"] for _, a in tags if a.get("data-dir", "").startswith(prefix)]

    def files(self, path: str) -> list[str]:
        """Return the names of the files in the archive folder ``path``."""
        listing = self.listing(path)
        return _FILE_NAME.findall(listing.decode())

    def download(self, path: str) -> bytes:
        """Return the content of the archive file at ``path``."""
        self._login()
        folder = path.rsplit("/", 1)[0]
        listing = self.listing(folder)
        tags = _tags(listing)
        link = next((a for _, a in tags if a.get("data-target") == path), None)
        if link is None:
            raise FileNotFoundError(f"No GRUAN file at {path}")

        data = {"target": path, "currentRecord": link["data-uid"]}
        url = self._request(link["href"], data).decode().strip()
        if not url.startswith(f"{BASE_URL}/"):
            raise RuntimeError(f"GRUAN download failed for {path}: {url}")
        return self._request(url)


def _site_codes(paths: list[str]) -> list[str]:
    """Return the GRUAN site codes of measurement system folders such as ``.../LIN-RS-01``."""
    return sorted({path.rsplit("/", 1)[-1].split("-")[0] for path in paths})


def _product_sites(product: str) -> list[str]:
    """Return the GRUAN sites with data in the file archive for one product."""
    with urllib.request.urlopen(BASE_URL + PRODUCT_PAGES[product], timeout=60) as response:
        tags = _tags(response.read())
    prefix = f"products/{product}/"
    return _site_codes([a["data-dir"] for _, a in tags if a.get("data-dir", "").startswith(prefix)])


def available_sites() -> dict[str, list[str]]:
    """Get a list of available GRUAN sites for each supported product.

    This does not require a gruan.org account.

    Returns
    -------
    dict[str, list[str]]
        Mapping of product names to lists of available site identifiers.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PRODUCT_PAGES)) as executor:
        sites = executor.map(_product_sites, PRODUCT_PAGES)
        return dict(zip(PRODUCT_PAGES, sites, strict=True))


class GRUAN:
    """Access `GRUAN <https://www.gruan.org/>`_ data from the GRUAN file archive.

    GRUAN is the Global Climate Observing System Reference Upper-Air Network. It provides
    high-quality measurements of atmospheric variables from ground to stratosphere
    through a global network of radiosonde stations.

    .. versionadded:: 0.59.0

    Parameters
    ----------
    product : str
        GRUAN data product. These currently include:
        - ``RS92-GDP.2``
        - ``RS41-GDP.1``
        - ``RS-11G-GDP.1``
        - ``IMS-100-GDP.2``
        - ``RS92-EDT.1``
        - ``RS41-EDT.1``
    site : str
        GRUAN station identifier. See :func:`available_sites` for available sites for each
        product.
    cachestore : cache.CacheStore | None, optional
        Cache store to use for downloaded files. If not provided, a disk cache store
        will be created under ``gruan/`` in ``PYCONTRAILS_CACHE_DIR``, or in the user
        cache directory if it is not set. Set to ``None`` to disable caching.
    username : str | None, optional
        gruan.org account name. If not provided, read from the ``GRUAN_USERNAME``
        environment variable.
    password : str | None, optional
        gruan.org account password. If not provided, read from the ``GRUAN_PASSWORD``
        environment variable.

    Notes
    -----
    Data are read from the `GRUAN file archive <https://www.gruan.org/data/file-archive/>`_.
    Downloading files with :meth:`get` requires a gruan.org account (register at
    https://www.gruan.org/user/registration). Listing sites, years and files does not.
    The file archive is a website without a published API. This class sends the requests
    that the archive pages send from a browser, so changes to the website can break it.

    The file archive has the following hierarchy::

        products/
            {product}/
                {SITE}-RS-{NN}/
                    {YYYY}/
                        <filename>.nc

    - {product} is the product name including its version (e.g. ``RS92-GDP.2``)
    - {SITE}-RS-{NN} is the measurement system (e.g. ``LIN-RS-01``). A site can have
      several systems (e.g. ``BAR-RS-01`` and ``BAR-RS-02``); :meth:`years` and
      :meth:`list_files` combine them.
    - {YYYY} is launch year
    - Filenames begin with the system and encode launch time and revision (parsed by
      ``extract_gruan_time``)

    Typical workflow:

        1. Call :func:`available_sites`
        2. Instantiate ``GRUAN(product, site)``
        3. Call ``years()``
        4. Call ``list_files(year)``
        5. Call ``get(filename)`` for an ``xarray.Dataset``

    """

    # Convenience access to available sites
    available_sites = staticmethod(available_sites)

    __slots__ = ("_archive", "cachestore", "product", "site")

    __marker = object()

    def __init__(
        self,
        product: str,
        site: str,
        cachestore: cache.CacheStore | None = __marker,  # type: ignore[assignment]
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        if product not in PRODUCT_PAGES:
            raise ValueError(
                f"Unknown GRUAN product: {product}. Known products: {list(PRODUCT_PAGES)}"
            )
        self.product = product
        self.site = site

        if cachestore is self.__marker:
            cache_root = cache._get_user_cache_dir()
            cache_dir = f"{cache_root}/gruan"
            cachestore = cache.DiskCacheStore(cache_dir=cache_dir)
        self.cachestore = cachestore

        self._archive = _FileArchive(
            PRODUCT_PAGES[product],
            username or os.environ.get("GRUAN_USERNAME"),
            password or os.environ.get("GRUAN_PASSWORD"),
        )

    def __repr__(self) -> str:
        return f"GRUAN(product='{self.product}', site='{self.site}')"

    @property
    def base_path_product(self) -> str:
        """Get the folder of the GRUAN data product in the file archive."""
        return f"products/{self.product}"

    def _system_folders(self) -> list[str]:
        """Return the archive folders of the measurement systems at the selected site."""
        systems = self._archive.folders(self.base_path_product)
        prefix = f"{self.base_path_product}/{self.site}-"
        out = [p for p in systems if p.startswith(prefix)]
        if not out:
            msg = f"Unknown GRUAN site '{self.site}' for product '{self.product}'."
            raise ValueError(f"{msg} Known sites: {_site_codes(systems)}")
        return out

    def years(self) -> list[int]:
        """Get a list of available years for the selected product and site."""
        return sorted(
            {
                int(path.rsplit("/", 1)[-1])
                for system in self._system_folders()
                for path in self._archive.folders(system)
            }
        )

    def list_files(self, year: int | None = None) -> list[str]:
        """List available files for a given year.

        Only the latest data version of each file is listed. The version is the last three
        digits of the file name, e.g. ``002`` in ``..._1-000-002.nc``.

        Parameters
        ----------
        year : int | None, optional
            Year to list files for. If ``None``, list files for all available years. The later
            may be time-consuming.

        Returns
        -------
        list[str]
            List of available GRUAN filenames for the specified year.
        """
        if year is None:
            years = self.years()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                per_year = executor.map(self.list_files, years)
                return sorted(file for files in per_year for file in files)

        files = sorted(
            file
            for system in self._system_folders()
            for file in self._archive.files(f"{system}/{year}")
        )
        if not files:
            available = self.years()
            if year not in available:
                msg = f"No data available for year {year}. Available years are: {available}"
                raise ValueError(msg)

        # Sorted names put the highest version of each file last
        latest = {file.rsplit("-", 1)[0]: file for file in files}
        return list(latest.values())

    def _archive_path(self, filename: str) -> str:
        """Return the path of a GRUAN file in the file archive."""
        system = filename.split("_", maxsplit=1)[0]
        year = extract_gruan_time(filename)[0].year
        return f"{self.base_path_product}/{system}/{year}/{filename}"

    def get(self, filename: str) -> xr.Dataset:
        """Download a GRUAN dataset by filename.

        Parameters
        ----------
        filename : str
            GRUAN filename to download, e.g. "LIN-RS-01_2_RS92-GDP_002_20210125T132400_1-000-001.nc"

        Returns
        -------
        xr.Dataset
            The GRUAN dataset retrieved from the file archive. If caching is enabled,
            the file is downloaded to the cache store and loaded from there on subsequent calls.
        """
        if self.cachestore is None:
            return self._get_no_cache(filename)
        return self._get_with_cache(filename)

    def _get_no_cache(self, filename: str) -> xr.Dataset:
        content = self._archive.download(self._archive_path(filename))

        with tempfile.NamedTemporaryFile(delete_on_close=False) as tmp:
            tmp.write(content)
            tmp.close()
            return xr.load_dataset(tmp.name)

    def _get_with_cache(self, filename: str) -> xr.Dataset:
        if self.cachestore is None:
            raise ValueError("Cachestore is not configured.")

        lpath = self.cachestore.path(filename)
        if self.cachestore.exists(lpath):
            return xr.open_dataset(lpath)

        content = self._archive.download(self._archive_path(filename))
        with open(lpath, "wb") as f:
            f.write(content)

        return xr.open_dataset(lpath)
