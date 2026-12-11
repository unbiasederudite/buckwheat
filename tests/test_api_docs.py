"""Tests of the API reference: what its page shows."""

import html
import inspect
import re
from pathlib import Path

import pytest
from pydantic import BaseModel
from scripts.build_api_docs import build

import buckwheat

PUBLIC_MODELS = [
    value
    for value in (getattr(buckwheat, name) for name in buckwheat.__all__)
    if isinstance(value, type) and issubclass(value, BaseModel)
]
FIELDS = [
    (model, name)
    for model in PUBLIC_MODELS
    for name in model.model_fields
    if name in model.__annotations__
]


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The API reference, built as `make docs` builds it."""
    output = tmp_path_factory.mktemp("site")
    build(output)
    return output


@pytest.fixture(scope="module")
def page(site: Path) -> str:
    """The page of the package."""
    return (site / f"{buckwheat.__name__}.html").read_text()


def visible_text(markup: str) -> str:
    markup = re.sub(r"<(style|script|svg)\b.*?</\1>", "", markup, flags=re.S)
    markup = re.sub(r'<div class="pdoc-code codehilite">.*?</pre>\s*</div>', "", markup, flags=re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def entry(page: str, field: str) -> tuple[str, str]:
    """Get a field's line (name, type and default) and the description under it."""
    shown = re.search(
        rf'<div id="{re.escape(field)}" class="classattr">(.*?)<a class="headerlink"[^>]*></a>'
        r'(.*?)(?=<div id="[\w.]+" class="classattr">|</section>)',
        page,
        re.S,
    )
    assert shown is not None, f"{field} is not on the page"
    return visible_text(shown[1]), visible_text(shown[2])


@pytest.mark.parametrize(
    "text",
    [
        "PydanticUndefined",
        "BeforeValidator",
        "SerializeAsAny",
        "Annotated[",
        "FieldInfo(",
        "Optional[",
        "Union[",
    ],
)
def test_the_api_reference_shows_no_pydantic_internals(page: str, text: str) -> None:
    assert text not in visible_text(page)


@pytest.mark.parametrize(
    ("field", "line"),
    [
        ("Model.litellm_model_id", "litellm_model_id : str"),
        ("Model.litellm_params", "litellm_params : dict[str, typing.Any] = {}"),
        ("Model.context_window", "context_window : int | None = None"),
        ("Agent.tools", "tools : list[ Tool ] = []"),
        ("Spend.cost_usd", "cost_usd : float | None = 0.0"),
        ("Spend.input_tokens", "input_tokens : int = 0"),
        ("TextPart.type", "type : Literal['text'] = 'text'"),
        ("Config.session_store", "session_store : SessionStore"),
        ("Config.tools", "tools : dict[str, Tool ] = {}"),
        ("Agent.compactor", "compactor : Compactor | None = None"),
        ("Turn.model_calls", "model_calls : list[ ModelCall ] = []"),
        ("Turn.id", "id : str = <generated>"),
        ("Message.id", "id : str = <generated>"),
    ],
)
def test_a_field_is_shown_with_its_type_and_default(page: str, field: str, line: str) -> None:
    assert entry(page, field)[0] == line


@pytest.mark.parametrize(("model", "name"), FIELDS, ids=lambda v: getattr(v, "__name__", v))
def test_every_public_field_shows_whether_it_is_required_its_default_and_a_description(
    page: str, model: type[BaseModel], name: str
) -> None:
    line, description = entry(page, f"{model.__name__}.{name}")
    field = model.model_fields[name]

    shown_default = line.partition(" = ")[2]
    if field.is_required():
        assert shown_default == ""
    elif name == "id":
        assert shown_default == "<generated>"
    else:
        assert shown_default == repr(field.get_default(call_default_factory=True))
    assert description


def test_the_part_alias_is_shown_as_its_types(page: str) -> None:
    assert "Part = TextPart | ToolCallPart | ToolResultPart " in visible_text(page)


def build_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, files: dict[str, str]
) -> str:
    """Write a package, build its reference as the script does and return the visible text."""
    (tmp_path / name).mkdir()
    for file_name, source in files.items():
        (tmp_path / name / file_name).write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr("scripts.build_api_docs._PACKAGE", name)
    build(tmp_path / "site")
    return visible_text((tmp_path / "site" / f"{name}.html").read_text())


# Each package has its own name: Python keeps an imported one, and would read it again.
@pytest.mark.parametrize(("name", "module"), [("absolute", "absolute.core"), ("relative", ".core")])
def test_an_imported_constant_is_described_by_the_module_it_is_imported_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, module: str
) -> None:
    files = {
        "__init__.py": f"from {module} import LIMIT\n__all__ = ['LIMIT']\n",
        "core.py": 'LIMIT = 10\n"""The limit of the core."""\n',
    }

    page = build_package(tmp_path, monkeypatch, name, files)

    assert "The limit of the core." in page


def test_an_equal_constant_of_another_module_does_not_lend_its_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "__init__.py": "from equal.core import LIMIT\n__all__ = ['LIMIT']\n",
        "core.py": "LIMIT = 10\n",
        "other.py": 'LIMIT = 10\n"""The limit of other things."""\n',
    }

    page = build_package(tmp_path, monkeypatch, "equal", files)

    assert "The limit of other things." not in page


@pytest.mark.parametrize("name", buckwheat.__all__)
def test_every_public_name_is_described(page: str, name: str) -> None:
    # Up to the next name or member: only the name's own description counts.
    own = re.search(rf'<section id="{name}">(.*?)(?:</section>|<div id="{name}\.)', page, re.S)

    assert own is not None, f"{name} is not on the page"
    assert '<div class="docstring">' in own[1]


def test_every_public_name_is_on_the_page(page: str) -> None:
    missing = [name for name in buckwheat.__all__ if f'id="{name}"' not in page]

    assert missing == []


def test_the_site_has_a_start_page_and_a_search_index_without_placeholders(site: Path) -> None:
    assert (site / "index.html").is_file()
    assert "PydanticUndefined" not in (site / "search.js").read_text()


def public_methods() -> list[tuple[str, str, object]]:
    """List the public methods of the public classes that the package defines, inherited too."""
    methods = {}
    for name in buckwheat.__all__:
        value = getattr(buckwheat, name)
        if not inspect.isclass(value):
            continue
        for base in reversed(value.__mro__):
            if base.__module__.startswith(f"{buckwheat.__name__}."):
                for method, member in vars(base).items():
                    function = getattr(member, "__func__", member)
                    if not method.startswith("_") and inspect.isfunction(function):
                        methods[name, method] = function
    return [(name, method, function) for (name, method), function in methods.items()]


@pytest.mark.parametrize(
    ("name", "method", "function"), public_methods(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_a_public_method_is_on_the_page_with_a_description_of_its_own(
    page: str, name: str, method: str, function: object
) -> None:
    # An override without a docstring is shown with the text of a base, even one of Python's.
    assert function.__doc__, f"{name}.{method} has no docstring"
    assert f'id="{name}.{method}"' in page or f'id="Plugin.{method}"' in page


@pytest.mark.parametrize("method", ["Plugin.check_setup", "PluginRegistry.register"])
def test_a_method_of_the_plugin_base_that_the_guide_names_is_on_the_page(
    page: str, method: str
) -> None:
    assert f'id="{method}"' in page


@pytest.mark.parametrize("method", ["Agent._run", "Tool._call"])
def test_a_method_that_plugin_authors_write_is_on_the_page(page: str, method: str) -> None:
    assert f'id="{method}"' in page


def test_the_marker_that_shows_a_private_method_is_not_printed(page: str) -> None:
    assert "@public" not in visible_text(page)


def test_a_search_result_does_not_show_the_marker_of_a_private_method(site: Path) -> None:
    index = (site / "search.js").read_text()

    assert '"buckwheat.Agent._run"' in index
    assert '"buckwheat.Tool._call"' in index
    assert "<p>@public</p>" not in index
    assert "@public" not in index
