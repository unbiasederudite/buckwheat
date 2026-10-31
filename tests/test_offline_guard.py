import socket

import pytest


def test_tests_that_are_not_live_cannot_reach_the_internet() -> None:
    with pytest.raises(RuntimeError, match="network"):
        socket.getaddrinfo("example.com", 443)


def test_loopback_stays_reachable_for_local_servers() -> None:
    assert socket.getaddrinfo("127.0.0.1", 9)
