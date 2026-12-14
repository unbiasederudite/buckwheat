"""The base of all plugins."""

from typing import Self

from pydantic import model_validator

from buckwheat.strict import StrictModel


class Plugin(StrictModel):
    """A StrictModel that checks its settings when it is created."""

    def check_setup(self) -> None:
        """Check the plugin's settings, without opening anything.

        Raises:
            ValueError: If a setting does not work.
        """

    @model_validator(mode="after")
    def _check_setup_when_created(self) -> Self:
        self.check_setup()
        return self
