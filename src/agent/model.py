"""Models: the language models an Agent may use."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Model(BaseModel):
    """A language model, reached through LiteLLM.

    Attributes:
        litellm_model_id: The LiteLLM model id, such as "openai/gpt-4o-mini".
        litellm_params: Extra arguments passed to every LiteLLM call, such as temperature.
    """

    model_config = ConfigDict(frozen=True)

    litellm_model_id: str
    litellm_params: dict[str, Any] = Field(default_factory=dict)
