"""Tests of finding, registering and building plugins."""

import re
import sys
from collections.abc import Callable
from importlib import import_module
from typing import ClassVar

import pytest

from buckwheat.agents.base import Agent
from buckwheat.exceptions import ConfigError
from buckwheat.memory.base import Memory
from buckwheat.plugin import Plugin
from fakes import EchoAgent
from plugin_samples.base import Greeter


def make_family() -> type[Greeter]:
    """A new, empty family whose built-in modules are those of `plugin_samples`."""

    class Family(Greeter):
        _plugins: ClassVar[dict[str, type[Plugin]]] = {}

    return Family


def make_polite(family: type[Greeter]) -> type[Greeter]:
    @family.register_plugin("polite")
    class Polite(family):  # type: ignore[valid-type,misc]
        def greet(self) -> str:
            return "Good day"

    return Polite


def test_get_plugin_imports_the_module_named_after_the_type_on_demand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "plugin_samples.lazy_one", raising=False)
    monkeypatch.delitem(Greeter._plugins, "lazy_one", raising=False)

    plugin = Greeter.get_plugin("lazy_one")

    assert plugin().greet() == "loaded lazily"
    assert "plugin_samples.lazy_one" in sys.modules


def test_get_plugin_returns_the_registered_class_without_building_it() -> None:
    family = make_family()
    polite = make_polite(family)

    assert family.get_plugin("polite") is polite


def test_get_plugin_accepts_a_dotted_path() -> None:
    assert Greeter.get_plugin("plugin_samples.unregistered:Quiet").__name__ == "Quiet"


def test_unknown_type_raises_config_error_naming_it() -> None:
    family = make_family()
    make_polite(family)

    with pytest.raises(ConfigError, match=r"^Unknown type 'rude'$"):
        family.get_plugin("rude")


def test_registering_a_class_of_another_family_is_rejected() -> None:
    family = make_family()
    other = Greeter.get_plugin("plugin_samples.unregistered:Quiet")

    with pytest.raises(ValueError, match="Cannot register type 'odd': not a subclass of Family"):
        family.register_plugin("odd")(other)


def test_registering_the_family_itself_is_rejected() -> None:
    family = make_family()

    with pytest.raises(ValueError, match="Cannot register type 'self': not a subclass of Family"):
        family.register_plugin("self")(family)


def test_registering_a_name_with_a_colon_is_rejected() -> None:
    family = make_family()

    with pytest.raises(ValueError, match="Cannot register type 'a:b': the name cannot contain"):
        family.register_plugin("a:b")(make_polite(family))


def test_registering_a_type_name_twice_is_rejected() -> None:
    family = make_family()
    polite = make_polite(family)

    with pytest.raises(ValueError, match="polite"):
        family.register_plugin("polite")(polite)


@pytest.mark.parametrize("path", ["no_such_module_xyz:Thing", "fakes:NoSuchClass"])
def test_bad_dotted_path_raises_config_error(path: str) -> None:
    with pytest.raises(ConfigError, match=path):
        Greeter.get_plugin(path)


@pytest.mark.parametrize("path", ["os:getcwd", "fakes:Call", "plugin_samples.base:Greeter"])
def test_a_path_to_something_that_is_not_a_plugin_of_the_family_is_rejected(path: str) -> None:
    with pytest.raises(ConfigError, match=f"Cannot load class '{path}': not a subclass of Greeter"):
        Greeter.get_plugin(path)


def test_a_missing_dependency_inside_a_builtin_is_not_reported_as_an_unknown_type() -> None:
    expected = (
        "Cannot load type 'needs_missing' "
        "(Caused by ModuleNotFoundError: No module named 'a_package_that_is_not_installed')"
    )
    with pytest.raises(ConfigError, match=re.escape(expected)):
        Greeter.get_plugin("needs_missing")


@pytest.mark.parametrize(
    ("type_name", "reason"),
    [
        ("raises_on_import", "RuntimeError: boom at import"),
        ("imports_a_missing_name", "ImportError: cannot import name 'no_such_name'"),
    ],
)
def test_a_builtin_that_fails_while_importing_is_a_config_error_with_the_reason(
    type_name: str, reason: str
) -> None:
    with pytest.raises(ConfigError, match=rf"Cannot load type {type_name!r} \(Caused by {reason}"):
        Greeter.get_plugin(type_name)


def test_unknown_type_containing_a_dot_is_reported_as_unknown() -> None:
    with pytest.raises(ConfigError, match=r"Unknown type 'rude\.polite'"):
        Greeter.get_plugin("rude.polite")


def test_build_plugin_on_the_family_builds_the_plugin_named_by_type() -> None:
    greeter = Greeter.build_plugin({"type": "lazy_one"})

    assert greeter.greet() == "loaded lazily"
    assert type(greeter).__name__ == "LazyOne"


def test_every_family_has_its_own_plugins_dict() -> None:
    families = Plugin.__subclasses__()

    assert Agent in families
    assert Memory in families
    assert all("_plugins" in family.__dict__ for family in families)
    assert len({id(family._plugins) for family in families}) == len(families)


def test_every_family_names_the_package_of_its_built_in_plugins() -> None:
    families = Plugin.__subclasses__()

    assert all("_package_name" in family.__dict__ for family in families)
    assert all(hasattr(import_module(family._package_name), "__path__") for family in families)


def test_build_plugin_leaves_the_callers_data_unchanged() -> None:
    data = {"type": "lazy_one"}

    Greeter.build_plugin(data)

    assert data == {"type": "lazy_one"}


def test_a_plugin_without_its_own_startup_check_passes_it() -> None:
    Greeter.build_plugin({"type": "lazy_one"}).check_setup()


def test_build_plugin_rejects_an_entry_that_is_not_an_object() -> None:
    with pytest.raises(ValueError, match="Invalid entry: must be an object"):
        Greeter.build_plugin("lazy_one")


@pytest.mark.parametrize(
    "use",
    [
        lambda: Plugin.register_plugin("anything")(EchoAgent),
        lambda: Plugin.get_plugin("anything"),
        lambda: Plugin.build_plugin({"type": "anything"}),
    ],
    ids=["register_plugin", "get_plugin", "build_plugin"],
)
def test_the_shared_plugin_base_says_which_classes_to_call(use: Callable[[], object]) -> None:
    message = "^Cannot use Plugin: call this on Agent, Tool, Memory or Compaction$"

    with pytest.raises(ValueError, match=message):
        use()
