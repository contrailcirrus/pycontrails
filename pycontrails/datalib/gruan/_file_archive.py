"""Support for listing and downloading from the GRUAN file archive."""

import html.parser
import http.cookiejar
import re
import urllib.parse
import urllib.request

#: GRUAN website
BASE_URL = "https://www.gruan.org"

#: File name after the file icon in a folder listing, with or without a download link around it
_FILE_NAME = re.compile(r'<i class="far fa-file me-1"></i>\s*([^\s<]+)')


def _tags(content: bytes) -> list[tuple[str, dict[str, str]]]:
    """Return the start tags of an HTML document by monkey patching HTMLParser."""
    tags: list[tuple[str, dict[str, str]]] = []
    parser = html.parser.HTMLParser()
    parser.handle_starttag = lambda tag, attrs: tags.append((tag, dict(attrs)))  # type: ignore
    parser.feed(content.decode())
    return tags


class FileArchive:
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
