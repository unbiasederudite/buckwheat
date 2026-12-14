"""Tests of the package's errors and the words that may describe one."""

import ast
import pathlib

from buckwheat import exceptions
from buckwheat.exceptions import AgentError, SessionBusyError, SessionNotFoundError

SOURCES = pathlib.Path(exceptions.__file__).parent


def test_every_exception_of_ours_is_an_agent_error() -> None:
    ours = [
        value
        for value in vars(exceptions).values()
        if isinstance(value, type)
        and issubclass(value, Exception)
        and value.__module__ == exceptions.__name__
    ]

    assert len(ours) >= 8
    assert all(issubclass(error, AgentError) for error in ours)


def test_a_busy_session_is_not_taken_for_a_missing_one() -> None:
    assert not issubclass(SessionBusyError, SessionNotFoundError)
    assert not issubclass(SessionNotFoundError, SessionBusyError)


def _our_error_names() -> set[str]:
    return {
        name
        for name, value in vars(exceptions).items()
        if isinstance(value, type) and issubclass(value, AgentError)
    }


def test_no_error_writes_its_cause_into_a_text() -> None:
    """A site writes the class, the message and `from`; the cause stays in `__cause__`."""
    users = [path.name for path in SOURCES.rglob("*.py") if "Caused by" in path.read_text()]

    assert users == []


def test_an_error_raised_from_a_cause_is_one_of_ours() -> None:
    """A plain error raised `from` a cause hides it: only ours, or a `ValueError`, may."""
    ours = _our_error_names() | {"ToolException", "ValueError"}  # LangChain's, made from our text
    raised = []
    for path in SOURCES.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Raise) and node.cause is not None and node.exc is not None:
                assert isinstance(node.exc, ast.Call), (path.name, node.lineno)
                assert isinstance(node.exc.func, ast.Name), (path.name, node.lineno)
                raised.append(node.exc.func.id)

    assert set(raised) <= ours
    assert len(raised) >= 15  # the scan really found them


def _message_texts() -> list[tuple[str, int, str]]:
    """Every `msg = ...` in `src`, as text with `{}` where a value is filled in."""
    found = []
    for path in SOURCES.rglob("*.py"):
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
