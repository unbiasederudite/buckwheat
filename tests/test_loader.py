"""Tests of loading objects from `module:name` paths."""

import os
from pathlib import Path

import pytest

from buckwheat.exceptions import ConfigError
from buckwheat.loader import load_function, load_object


def test_load_object_returns_the_named_attribute_of_a_module() -> None:
    assert load_object("os.path:join") is os.path.join


def test_the_name_after_the_colon_may_be_dotted() -> None:
    assert load_object("os:path.join") is os.path.join


@pytest.mark.parametrize(
    ("path", "problem"),
    [
        ("os.path", "module:name"),
        (":thing", "module:name"),
        ("os.path:", "module:name"),
        ("bad name:thing", "invalid format"),
        ("no_such_module_anywhere:thing", "no_such_module_anywhere"),
        ("os.path:no_such_attribute", "no_such_attribute"),
    ],
)
def test_a_bad_path_raises_config_error_naming_the_path(path: str, problem: str) -> None:
    with pytest.raises(ConfigError, match=rf"Cannot load {path!r}.*{problem}"):
        load_object(path)


def test_load_function_returns_a_callable() -> None:
    assert load_function("os.path:join", "path") is os.path.join


def test_load_function_names_the_config_key_when_the_object_is_not_callable() -> None:
    with pytest.raises(ConfigError, match=r"Invalid 'entrypoint': 'os:sep' is not callable"):
        load_function("os:sep", "entrypoint")


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ('raise RuntimeError("boom at import")\n', "RuntimeError: boom at import"),
        ("def broken(:\n", "SyntaxError"),
    ],
    ids=["raises", "syntax_error"],
)
def test_a_module_that_fails_while_importing_is_a_config_error_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, reason: str
) -> None:
    (tmp_path / "broken_module.py").write_text(source)
    monkeypatch.syspath_prepend(tmp_path)

    # A syntax error is described with the lines that show where it is, before its name.
    with pytest.raises(
        ConfigError, match=rf"(?s)Cannot load 'broken_module:x' \(Caused by .*{reason}"
    ):
        load_object("broken_module:x")
