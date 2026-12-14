"""Test-wide setup: only tests marked `live` may use the internet."""

import ipaddress
import logging
import os
import random
import socket
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from scripted_provider import Reply, ScriptedProvider

# Must be set before litellm is imported: otherwise importing it downloads a price table.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
# Also before the import: otherwise LiteLLM loads a .env it finds, hiding a missing variable.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
# Tests never send traces, whatever the shell says: this name wins over the other tracing ones.
os.environ["LANGSMITH_TRACING_V2"] = "false"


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


def _check_address(address: object) -> None:
    if isinstance(address, tuple):  # not the path of a local (Unix) socket
        _check_local(address[0])


@pytest.fixture(autouse=True)
def _no_internet_unless_live(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("live"):
        return
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sendto = socket.socket.sendto

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        _check_local(host)
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(self: socket.socket, address: Any) -> None:
        _check_address(address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        _check_address(address)
        return real_connect_ex(self, address)

    def sendto(self: socket.socket, data: Any, *args: Any) -> int:
        _check_address(args[-1])  # the address comes last, after optional flags
        return real_sendto(self, data, *args)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", sendto)


@pytest.fixture
def providers() -> Iterator[list[ScriptedProvider]]:
    """The local providers a test started, stopped when the test ends."""
    started: list[ScriptedProvider] = []
    yield started
    for provider in started:
        provider.close()
    for provider in started:
        assert provider.unscripted_requests == 0, "the provider got more requests than replies"
        assert provider.wrong_path_requests == 0, "the provider got a request for another path"


@pytest.fixture
def scripted(
    fake_api_key: None, providers: list[ScriptedProvider]
) -> Callable[..., ScriptedProvider]:
    """Start a local provider that plays the given replies."""

    def start(*replies: Reply) -> ScriptedProvider:
        providers.append(ScriptedProvider(list(replies)).start())
        return providers[-1]

    return start


@pytest.fixture
def fake_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A key for the calls to a local provider."""
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")


@pytest.fixture
def serve(
    fake_api_key: None, providers: list[ScriptedProvider]
) -> Callable[[Callable[[dict[str, Any]], Reply]], ScriptedProvider]:
    """Start a local provider that answers with a function."""

    def start(responder: Callable[[dict[str, Any]], Reply]) -> ScriptedProvider:
        providers.append(ScriptedProvider([], responder=responder).start())
        return providers[-1]

    return start


@pytest.fixture
def smart_provider(fake_api_key: None) -> Iterator[Callable[..., Any]]:
    """Start a `SmartProvider` with the given context windows; stopped when the test ends."""
    from fakes import SUMMARY_INSTRUCTIONS
    from fuzz_support import SmartProvider

    started: list[SmartProvider] = []

    def start(small: int, large: int, **fields: Any) -> SmartProvider:
        windows = {"gpt-4o-mini": small, "gpt-4o": large}
        started.append(SmartProvider(windows, SUMMARY_INSTRUCTIONS, random.Random(0), **fields))  # noqa: S311
        return started[-1]

    yield start
    for provider in started:
        provider.close()


@pytest.fixture
def record_debug_logs(caplog: pytest.LogCaptureFixture) -> None:
    """Let `caplog` see every event of the package."""
    caplog.set_level(logging.DEBUG, logger="buckwheat")


@pytest.fixture(params=["run", "arun"])
def method(request: pytest.FixtureRequest) -> str:
    """The CompletionRunner method under test: `run` or `arun`."""
    return str(request.param)
