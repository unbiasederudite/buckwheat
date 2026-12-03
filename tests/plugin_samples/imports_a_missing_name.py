"""A sample plugin module whose import fails on a missing name."""

from os import no_such_name  # type: ignore[attr-defined]  # noqa: F401
