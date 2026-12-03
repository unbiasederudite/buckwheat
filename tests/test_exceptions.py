"""Tests of the package's errors and the words that may describe one."""

import ast
import asyncio
import pathlib

import pytest

from buckwheat import exceptions
from buckwheat.exceptions import (
    AgentError,
    AgentFailedError,
    ConfigError,
    SessionBusyError,
    ToolFailedError,
    describe_error,
)


def test_every_exception_of_ours_is_an_agent_error() -> None:
    ours = [
        value
        for value in vars(exceptions).values()
        if isinstance(value, type)
        and issubclass(value, Exception)
        and value.__module__ == exceptions.__name__
    ]

    assert len(ours) >= 9
    assert all(issubclass(error, AgentError) for error in ours)


def test_an_error_of_ours_is_described_with_its_text() -> None:
    assert describe_error(ToolFailedError("Cannot run 'x': timed out")) == (
        "ToolFailedError: Cannot run 'x': timed out"
    )
    assert describe_error(SessionBusyError("Session 's1' is busy")) == (
        "SessionBusyError: Session 's1' is busy"
    )


def test_a_foreign_error_is_described_only_by_its_class_name_unless_asked_to_show_it() -> None:
    assert describe_error(RuntimeError("password=hunter2")) == "RuntimeError"
    assert describe_error(KeyError("sk-private")) == "KeyError"
    assert describe_error(RuntimeError("password=hunter2"), show_message=True) == (
        "RuntimeError: password=hunter2"
    )


def test_a_config_error_is_hidden_unless_asked_since_it_may_quote_foreign_text() -> None:
    error = ConfigError("Cannot load 'x:y' (Caused by RuntimeError: key sk-private)")

    assert describe_error(error) == "ConfigError"
    assert describe_error(error, show_message=True) == f"ConfigError: {error}"


def test_a_note_added_to_an_error_is_never_described_because_anyone_can_add_one() -> None:
    error = AgentFailedError("Cannot run graph")
    error.add_note("key sk-private, added by some library")

    assert describe_error(error) == "AgentFailedError: Cannot run graph"
    assert describe_error(error, show_message=True) == "AgentFailedError: Cannot run graph"


@pytest.mark.parametrize("show_message", [False, True])
def test_an_error_without_text_is_its_class_name_and_a_cancellation_too(
    show_message: bool,
) -> None:
    assert describe_error(ToolFailedError(), show_message=show_message) == "ToolFailedError"
    assert describe_error(asyncio.CancelledError(), show_message=show_message) == "CancelledError"


def test_no_module_but_exceptions_writes_the_type_of_an_error_into_a_text_by_hand() -> None:
    """The one rule for the words about a foreign error lives in `describe_error`."""
    users = {
        path.name
        for path in pathlib.Path("src").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute)
        and node.attr == "__name__"
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "type"
        and isinstance(node.value.args[0], ast.Name)
        and node.value.args[0].id == "error"
    }

    assert users == {"exceptions.py"}


def _raised_with(function: ast.AST, assignment: ast.Assign) -> str:
    """The class of the first `SomethingError(msg)` that follows an assignment of `msg`."""
    calls = [
        (node.lineno, node.func.id)
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id.endswith("Error")
        and [ast.unparse(argument) for argument in node.args] == ["msg"]
        and node.lineno > assignment.lineno
    ]
    return min(calls)[1]


def test_only_a_config_error_shows_the_text_of_its_cause() -> None:
    """The one rule: `show_message=True` is only for the cause in a `ConfigError`.

    It holds whenever the code runs, because without it only the class of a `ConfigError` is
    shown. A cause is written `... (Caused by X)`, at the end of the message.
    """
    causes = []
    shown = 0
    for path in pathlib.Path("src").rglob("*.py"):
        tree = ast.parse(path.read_text())
        shown += sum(
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "describe_error"
            and any(keyword.arg == "show_message" for keyword in node.keywords)
            for node in ast.walk(tree)
        )
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(function):
                if not (isinstance(node, ast.Assign) and "Caused by" in ast.unparse(node)):
                    continue
                where = f"{path.name}:{node.lineno}"
                assert ast.unparse(node.targets[0]) == "msg", where
                assert isinstance(node.value, ast.JoinedStr), where
                *_, before, value, after = node.value.values
                assert isinstance(before, ast.Constant), where
                assert str(before.value).endswith("(Caused by "), where
                assert isinstance(after, ast.Constant), where
                assert after.value == ")", where
                assert isinstance(value, ast.FormattedValue), where
                raised = _raised_with(function, node)
                show_message = raised == "ConfigError"
                flag = ", show_message=True" if show_message else ""
                expected = f"describe_error(error{flag})"
                assert ast.unparse(value.value) == expected, (where, raised)
                causes.append(show_message)

    assert causes.count(True) >= 8  # the scan really found them
    assert causes.count(False) >= 4
    # `show_message` appears nowhere else: not in a log call or any other text
    assert shown == causes.count(True)


def _message_texts() -> list[tuple[str, int, str]]:
    """Every `msg = ...` in `src`, as text with `{}` where a value is filled in."""
    found = []
    for path in pathlib.Path("src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "msg" for target in node.targets
            ):
                text = "".join(
                    part.value
                    if isinstance(part, ast.Constant) and isinstance(part.value, str)
                    else "{}"
                    for part in ast.walk(node.value)
                    if isinstance(part, ast.Constant | ast.FormattedValue)
                )
                found.append((path.name, node.lineno, text))
    return found


def test_every_message_has_the_one_shape_of_our_messages() -> None:
    """A capital, no period, no class name, and one colon at most before the reason."""
    texts = _message_texts()
    problems = []
    for name, line, text in texts:
        first_line = text.split("\n")[0]
        unquoted = "".join(first_line.split("'")[::2])  # a colon inside quotes is a value
        if not (text[:1].isupper() or text.startswith("{}")):
            problems.append((name, line, "starts without a capital"))
        if text.rstrip().endswith("."):
            problems.append((name, line, "ends with a period"))
        if any(word.endswith("Error") for word in text.replace("(", " ").split()):
            problems.append((name, line, "names a class"))
        if unquoted.count(":") > 1:
            problems.append((name, line, "has more than one colon"))

    assert not problems
    assert len(texts) > 40  # the scan really looked
