"""The builder of the API reference: pdoc, corrected for Pydantic and type aliases."""

# pdoc shows Pydantic's `PydanticUndefined` placeholder as a default, and the details inside
# `Annotated` as part of a type. Its guide allows changing its documentation objects before
# rendering them: https://pdoc.dev/docs/pdoc.html

import ast
import inspect
from functools import reduce
from importlib.util import resolve_name
from operator import or_
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

from pdoc import doc, render
from pdoc.doc_types import empty
from pydantic import BaseModel
from pydantic.fields import FieldInfo

_PACKAGE = "buckwheat"
_OUTPUT_PATH = Path(__file__).parent.parent / "site"


def build(output_directory: Path) -> None:
    """Write the API reference of the package.

    Args:
        output_directory: The folder to write the pages in; made if it does not exist.
    """
    render.configure(docformat="google")
    module = doc.Module.from_name(_PACKAGE)
    _correct(module)
    # As `pdoc.pdoc` does, which cannot take a changed module, but for the package's page only.
    modules = {module.fullname: module}
    # pdoc removes the `@public` marker from a page, but shows it in a search result.
    search_index = render.search_index(modules).replace("@public", "")
    output_directory.mkdir(parents=True, exist_ok=True)
    for file_name, content in (
        (f"{module.fullname}.html", render.html_module(module, modules)),
        ("index.html", render.html_index(modules)),
        ("search.js", search_index),
    ):
        (output_directory / file_name).write_text(content, encoding="utf-8")


def _correct(module: doc.Module) -> None:
    for member in module.members.values():
        if isinstance(member, doc.Class) and issubclass(member.obj, BaseModel):
            _correct_fields(member, member.obj)
        elif isinstance(member, doc.Variable):
            if not member.docstring:
                member.docstring = _imported_docstring(module.obj, member.name)
            if get_origin(member.default_value) is Annotated:
                member.default_value = get_args(member.default_value)[0]


def _imported_docstring(package: ModuleType, name: str) -> str:
    # An object such as a type alias does not say where it was defined, so pdoc loses the docstring
    # of an imported one. Read it from the module that the package imports the name from.
    for statement in ast.parse(inspect.getsource(package)).body:
        if not isinstance(statement, ast.ImportFrom):
            continue
        for imported in statement.names:
            if (imported.asname or imported.name) == name:
                source_name = "." * statement.level + (statement.module or "")
                source = doc.Module.from_name(resolve_name(source_name, package.__name__))
                member = source.members.get(imported.name)
                return member.docstring if member else ""
    return ""


def _correct_fields(page_class: doc.Class, model: type[BaseModel]) -> None:
    # Without `include_extras`, `Annotated[X, ...]` becomes X, also inside a list or dict.
    types = get_type_hints(model)
    for member in page_class.members.values():
        field = model.model_fields.get(member.name)
        if field is not None and isinstance(member, doc.Variable):
            member.annotation = _with_bars(types[member.name])
            member.default_value = empty if field.is_required() else _shown_default(field)


class _Generated:
    def __repr__(self) -> str:
        return "<generated>"


def _shown_default(field: FieldInfo) -> Any:
    default = field.get_default(call_default_factory=True)
    # A default made anew each time, such as an id, must not show one example as its value.
    return default if default == field.get_default(call_default_factory=True) else _Generated()


def _with_bars(annotation: Any) -> Any:
    # Without its `Annotated`, `Annotated[X, ...] | None` is written `Optional[X]`, not `X | None`.
    return reduce(or_, get_args(annotation)) if get_origin(annotation) is Union else annotation


if __name__ == "__main__":
    build(_OUTPUT_PATH)
