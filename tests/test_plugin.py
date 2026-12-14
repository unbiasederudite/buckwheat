"""Tests of the Plugin base: the check of a plugin's settings and what its repr hides."""

import pytest
from pydantic import ValidationError

from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.plugin import Plugin
from fakes import SMALL, FailingAgent


def test_a_plugin_that_fails_its_setup_check_cannot_be_created() -> None:
    class Picky(Plugin):
        def check_setup(self) -> None:
            msg = "Invalid 'path': nothing there"
            raise ValueError(msg)

    with pytest.raises(ValidationError, match="Invalid 'path': nothing there"):
        Picky()


@pytest.mark.parametrize(
    "plugin",
    [
        FailingAgent(
            instructions="x",
            name="helper",
            model=SMALL,
            model_params={"api_key": "sk-REPR-SECRET"},
            error=RuntimeError(),
        ),
        SummarizeCompactor(
            model=SMALL,
            model_params={"api_key": "sk-REPR-SECRET"},
            instructions="x",
            threshold=0.8,
            keep_recent_turns=1,
        ),
    ],
    ids=["agent", "compactor"],
)
def test_the_model_params_of_a_plugin_are_not_part_of_its_repr(plugin: Plugin) -> None:
    assert "sk-REPR-SECRET" not in repr(plugin)
    assert "small" in repr(plugin)
