import os

import pytest

from agent.exceptions import ConfigError
from agent.loader import load_object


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
