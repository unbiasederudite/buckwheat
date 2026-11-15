from pathlib import Path

import pytest

import sample_library
from agent.exceptions import ConfigError
from agent.libraries import apply_library_settings


@pytest.fixture(autouse=True)
def _restore_sample_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sample_library, "verbose", sample_library.verbose)
    monkeypatch.setattr(sample_library, "retries", sample_library.retries)


def test_settings_are_set_on_the_named_module() -> None:
    apply_library_settings({"sample_library": {"verbose": True, "retries": 5}})

    assert sample_library.verbose is True
    assert sample_library.retries == 5


def test_an_unknown_attribute_names_module_and_attribute_in_the_error() -> None:
    with pytest.raises(ConfigError, match=r"sample_library.*telemetry"):
        apply_library_settings({"sample_library": {"telemetry": False}})


def test_a_non_bool_value_for_a_bool_setting_is_rejected_by_type_and_never_repeated() -> None:
    with pytest.raises(ConfigError) as error:
        apply_library_settings({"sample_library": {"verbose": "s3cret-value"}})

    assert str(error.value) == (
        "Library 'sample_library' setting 'verbose' must be true or false, got str"
    )
    assert sample_library.verbose is False


def test_an_unknown_module_names_itself_in_the_error() -> None:
    with pytest.raises(ConfigError, match=r"no_such_library"):
        apply_library_settings({"no_such_library": {"verbose": True}})


def test_a_library_that_fails_while_importing_is_a_config_error_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "broken_library.py").write_text('raise RuntimeError("boom at import")\n')
    monkeypatch.syspath_prepend(tmp_path)

    with pytest.raises(
        ConfigError, match=r"Cannot load library 'broken_library': RuntimeError: boom"
    ):
        apply_library_settings({"broken_library": {"verbose": True}})
