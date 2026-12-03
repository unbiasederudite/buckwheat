"""Tests that every Pydantic field has a docstring below it."""

import ast
from pathlib import Path

import buckwheat

SOURCES = Path(buckwheat.__file__).parent


def _is_model(node: ast.ClassDef, classes: dict[str, ast.ClassDef]) -> bool:
    bases = [ast.unparse(base) for base in node.bases]
    return any(
        base in {"BaseModel", "StrictModel", "BaseChatModel"}
        or (base in classes and _is_model(classes[base], classes))
        for base in bases
    )


def test_every_pydantic_field_is_described_in_a_docstring_below_it() -> None:
    trees = [ast.parse(path.read_text()) for path in SOURCES.rglob("*.py")]
    classes = {n.name: n for tree in trees for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    missing = []
    for node in (node for node in classes.values() if _is_model(node, classes)):
        for statement, following in zip(node.body, [*node.body[1:], None], strict=True):
            if not isinstance(statement, ast.AnnAssign):
                continue
            name = ast.unparse(statement.target)
            is_field = not name.startswith("_") and name != "model_config"
            if not is_field or "ClassVar" in ast.unparse(statement.annotation):
                continue
            described = isinstance(following, ast.Expr) and isinstance(
                following.value, ast.Constant
            )
            if not described:
                missing.append(f"{node.name}.{name}")

    assert sorted(missing) == []
