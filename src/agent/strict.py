"""The base of our pydantic models."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """A model that is frozen, rejects unknown fields and never prints input values in errors."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
