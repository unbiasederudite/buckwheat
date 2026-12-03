"""The base of the package's Pydantic models."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """A frozen Pydantic model that rejects unknown fields and hides input values in errors."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
