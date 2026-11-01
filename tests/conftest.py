"""Test-wide setup: only tests marked `live` may use the internet."""

import ipaddress
import os
import socket
from typing import Any

import pytest

# Must be set before litellm is imported: otherwise importing it downloads a price table.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
# Also before the import: otherwise LiteLLM loads a .env it finds, hiding a missing variable.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")


def _check_local(host: object) -> None:
    if not isinstance(host, str):
        return
    try:
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if not local:
        msg = f"Blocked network access to {host!r}: only tests marked `live` may use the internet"
        raise RuntimeError(msg)


@pytest.fixture(autouse=True)
def _no_internet_unless_live(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("live"):
        return
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        _check_local(host)
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple):
            _check_local(address[0])
        real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
