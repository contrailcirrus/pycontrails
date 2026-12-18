"""Skip notebooks whose data server doesn't accept connections."""

import socket

import pytest

#: Host and port of the server each notebook downloads from
SERVERS = {"ARPEGE.ipynb": ("ftp.umr-cnrm.fr", 21)}


def _reachable(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=10):
            return True
    except OSError:
        return False


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip every cell of a notebook in ``SERVERS`` whose server is unreachable."""
    for name, (host, port) in SERVERS.items():
        nb_items = [item for item in items if item.path.name == name]
        if nb_items and not _reachable(host, port):
            skip = pytest.mark.skip(reason=f"{host}:{port} is unreachable")
            for item in nb_items:
                item.add_marker(skip)
