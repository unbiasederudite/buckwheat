"""Tests of the guard that keeps tests offline."""

import os
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

OUTSIDE = ("192.0.2.1", 9)  # reserved for documentation: nothing is there


@pytest.mark.parametrize(
    ("kind", "reach"),
    [
        (socket.SOCK_STREAM, lambda sock: sock.connect(OUTSIDE)),
        (socket.SOCK_STREAM, lambda sock: sock.connect_ex(OUTSIDE)),
        (socket.SOCK_DGRAM, lambda sock: sock.sendto(b"x", OUTSIDE)),
    ],
    ids=["connect", "connect_ex", "sendto"],
)
def test_a_socket_of_a_test_that_is_not_live_cannot_leave_the_machine(
    kind: socket.SocketKind, reach: Callable[[socket.socket], object]
) -> None:
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.settimeout(0.1)

        with pytest.raises(RuntimeError, match="network"):
            reach(sock)


def test_tests_that_are_not_live_cannot_look_up_a_name_on_the_internet() -> None:
    with pytest.raises(RuntimeError, match="network"):
        socket.getaddrinfo("example.com", 443)


def test_loopback_stays_reachable_for_local_servers() -> None:
    assert socket.getaddrinfo("127.0.0.1", 9)


def after_conftest(check: str, **variables: str) -> int:
    """Run Python code in a new process that has just imported conftest."""
    done = subprocess.run(  # noqa: S603  (our own interpreter and code)
        [sys.executable, "-c", f"import sys, conftest; {check}"],
        cwd=Path(__file__).parent,
        env={**os.environ, **variables},
        check=False,
    )
    return done.returncode


def test_conftest_does_not_load_litellm_so_its_settings_come_first() -> None:
    # LiteLLM reads them as it is imported: later, it may load a .env and download its prices.
    assert after_conftest("sys.exit('litellm' in sys.modules)") == 0


@pytest.mark.parametrize(
    "variable", ["LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2"]
)
def test_tracing_switched_on_in_the_shell_is_off_in_tests(variable: str) -> None:
    check = "from langsmith import utils; sys.exit(utils.tracing_is_enabled())"

    assert after_conftest(check, **{variable: "true"}) == 0
