"""The numeric settings of limits and compaction accept numbers, and nothing that looks like one."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from buckwheat import Config
from buckwheat.config import load_config
from buckwheat.exceptions import ConfigError

BASE: dict[str, Any] = {
    "session_store": {"type": "in_memory"},
    "models": {"small": {"litellm_model_id": "test/small"}},
    "agents": {"a": {"type": "fakes:EchoAgent", "instructions": "x", "model": "small"}},
    "tools": {"t": {"type": "python", "function": "tool_samples:add"}},
}
COMPACTOR = {
    "type": "summarize",
    "model": "small",
    "instructions": "Summarize.",
    "threshold": 0.8,
    "keep_recent_turns": 2,
}


def load(tmp_path: Path, where: str, field: str, value: object) -> None:
    config = json.loads(json.dumps(BASE))
    if where == "config":
        config[field] = value
    elif where == "agent":
        config["agents"]["a"][field] = value
    elif where == "tool":
        config["tools"]["t"][field] = value
    elif where == "model":
        config["models"]["small"][field] = value
    else:
        config["agents"]["a"]["compactor"] = {**COMPACTOR, field: value}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    load_config(path)


INTEGER_SETTINGS = [
    ("tool", "max_result_chars"),
    ("agent", "max_model_calls"),
    ("model", "context_window"),
    ("compactor", "keep_recent_turns"),
]
NUMBER_SETTINGS = [("tool", "timeout"), ("compactor", "threshold")]


@pytest.mark.parametrize(("where", "field"), INTEGER_SETTINGS)
@pytest.mark.parametrize("value", [True, "10", 2.0, 1.5, float("inf")], ids=repr)
def test_an_integer_setting_rejects_what_only_looks_like_an_integer(
    tmp_path: Path, where: str, field: str, value: object
) -> None:
    with pytest.raises(ConfigError, match=field):
        load(tmp_path, where, field, value)


@pytest.mark.parametrize(("where", "field"), NUMBER_SETTINGS)
@pytest.mark.parametrize("value", [True, "0.5", float("nan"), float("inf")], ids=repr)
def test_a_number_setting_rejects_what_only_looks_like_a_number(
    tmp_path: Path, where: str, field: str, value: object
) -> None:
    with pytest.raises(ConfigError, match=field):
        load(tmp_path, where, field, value)


@pytest.mark.parametrize(("where", "field"), [*INTEGER_SETTINGS, *NUMBER_SETTINGS])
@pytest.mark.parametrize("value", [0, -1], ids=repr)
def test_a_setting_that_is_zero_or_negative_is_rejected(
    tmp_path: Path, where: str, field: str, value: object
) -> None:
    with pytest.raises(ConfigError, match=field):
        load(tmp_path, where, field, value)


@pytest.mark.parametrize(("where", "field"), INTEGER_SETTINGS)
@pytest.mark.parametrize("value", [1, 10, 10**9])
def test_an_integer_setting_accepts_integers(
    tmp_path: Path, where: str, field: str, value: int
) -> None:
    load(tmp_path, where, field, value)


@pytest.mark.parametrize(
    ("where", "field", "value"),
    [
        ("tool", "timeout", 1),
        ("tool", "timeout", 0.05),
        ("compactor", "threshold", 1),
        ("compactor", "threshold", 0.01),
    ],
)
def test_a_number_setting_accepts_integers_and_decimals(
    tmp_path: Path, where: str, field: str, value: float
) -> None:
    load(tmp_path, where, field, value)


@pytest.mark.parametrize(
    ("where", "field"),
    [
        ("config", "max_tool_results_chars"),
        ("agent", "max_model_call"),
        ("tool", "timeout_seconds"),
    ],
)
def test_a_misspelled_setting_is_rejected_by_name(tmp_path: Path, where: str, field: str) -> None:
    with pytest.raises(ConfigError, match=rf"{field}\s+Extra inputs"):
        load(tmp_path, where, field, 5)


# --- a value that is not a name is never repeated in an error ---

MARKER = "ZZ-MARKER-ZZ"
# The example with the settings it leaves out added, so that every setting is checked.
EXAMPLE = json.loads(
    (Path(__file__).parent.parent / "examples" / "quick_start" / "config.json").read_text()
)
EXAMPLE["models"]["gpt-4o-mini"]["context_window"] = 128000
EXAMPLE["tools"]["current_time"].update(timeout=10, max_result_chars=1000)
# The keys whose value is the name of something: an error repeats it so that a typo can be seen.
NAMED = {"type", "function", "entrypoint", "model", "tools"}


def leaf_paths(node: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """The path to every leaf of a config, and an extra unknown key in every object."""
    if isinstance(node, dict):
        paths = [(*path, "unknown_key")]
        for key, value in node.items():
            paths.extend(leaf_paths(value, (*path, key)))
        return paths
    if isinstance(node, list):
        return [p for i, item in enumerate(node) for p in leaf_paths(item, (*path, i))]
    return [path]


def test_the_checked_config_sets_every_setting() -> None:
    config = Config.model_validate(EXAMPLE)
    agents = list(config.agents.values())
    compactors = [agent.compactor for agent in agents if agent.compactor is not None]
    plugins = [config.session_store, *config.tools.values(), *agents, *compactors]
    parts: list[BaseModel] = [config, *config.models.values(), *plugins]

    unset = {
        f"{type(part).__name__}.{name}"
        for part in parts
        for name in type(part).model_fields
        if name not in part.model_fields_set
    }

    assert unset == set()


def planted(path: tuple[Any, ...], value: object) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(json.dumps(EXAMPLE))
    node: Any = config
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return config


@pytest.mark.parametrize("path", leaf_paths(EXAMPLE), ids=lambda p: ".".join(map(str, p)))
@pytest.mark.parametrize("value", [MARKER, [MARKER], {"k": MARKER}], ids=["text", "list", "object"])
def test_a_bad_value_is_never_repeated_unless_it_is_a_name(
    tmp_path: Path, path: tuple[Any, ...], value: object
) -> None:
    from buckwheat.bootstrap import build_harness

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(planted(path, value)))

    try:
        build_harness(load_config(config_path))
    except ConfigError as error:
        message = str(error)
    else:
        return  # the value was accepted
    named = any(key in NAMED for key in path if isinstance(key, str))
    assert named or MARKER not in message, f"{'.'.join(map(str, path))}: {message}"
