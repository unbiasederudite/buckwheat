"""Checks of names."""

from collections.abc import Sequence
from typing import Protocol


class Named(Protocol):
    """Something with a name, such as an Agent or a Tool."""

    @property
    def name(self) -> str:
        """The name."""
        ...


def find_repeated_name(named: Sequence[Named]) -> str | None:
    """Find a name that is used twice.

    Args:
        named: The objects to check, such as Agents or Tools.

    Returns:
        The first name used twice; None if all the names differ.
    """
    names = [item.name for item in named]
    return next((name for name in names if names.count(name) > 1), None)
