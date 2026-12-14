"""The library reads no environment variables: no module of `src` touches `os.environ`."""

import ast
from pathlib import Path

import buckwheat

NAMES = {"environ", "getenv", "putenv"}
SOURCES = Path(buckwheat.__file__).parent


def test_no_module_reads_the_environment() -> None:
    paths = list(SOURCES.rglob("*.py"))
    found = [
        f"{path.name}:{node.lineno}"
        for path in paths
        for node in ast.walk(ast.parse(path.read_text()))
        if (isinstance(node, ast.Attribute) and node.attr in NAMES)
        or (isinstance(node, ast.alias) and node.name in NAMES)  # from os import environ
    ]

    assert len(paths) > 20  # the scan really looked
    assert found == []
