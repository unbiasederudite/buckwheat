"""The Model, a language model."""

from collections.abc import Mapping
from typing import Any, Self

from pydantic import Field

from buckwheat.strict import StrictModel


class Model(StrictModel):
    """A language model."""

    litellm_id: str
    """The id of the model as LiteLLM names it, with the provider, such as `openai/gpt-4o-mini`."""

    litellm_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for every LiteLLM call, such as timeouts or prices; none if not set."""

    context_window: int | None = Field(default=None, gt=0, strict=True)
    """The most input tokens the Model accepts; LiteLLM's figure if not set."""

    def with_params(self, params: Mapping[str, Any]) -> Self:
        """Copy the Model with more arguments.

        Args:
            params: The arguments to add; they replace ones of the same name.

        Returns:
            The copy.
        """
        return self.model_copy(update={"litellm_params": {**self.litellm_params, **params}})

    def get_context_window(self) -> int | None:
        """Get the most input tokens the Model accepts.

        Returns:
            `context_window` if set, else LiteLLM's figure; None if unknown.
        """
        if self.context_window is not None:
            return self.context_window
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        try:
            return litellm.get_model_info(self.litellm_id).get("max_input_tokens")
        except litellm.exceptions.ModelNotMappedError:
            return None
