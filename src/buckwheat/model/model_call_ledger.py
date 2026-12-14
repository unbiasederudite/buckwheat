"""The ModelCallLedger, the record of model calls."""

from buckwheat.model.model_call import ModelCall
from buckwheat.model.spend import Spend


class ModelCallLedger:
    """A running record of model calls, with their Spend."""

    def __init__(self) -> None:
        """Create an empty ModelCallLedger."""
        self._calls: list[ModelCall] = []

    def __len__(self) -> int:
        """Count the calls recorded.

        Returns:
            The number of calls.
        """
        return len(self._calls)

    @property
    def calls(self) -> list[ModelCall]:
        """The calls recorded, in order."""
        return list(self._calls)

    def record(self, model_id: str, message_id: str, spend: Spend) -> ModelCall:
        """Record what one model call spent.

        Args:
            model_id: The id of the model that responded, without the provider.
            message_id: The id of the Message the model replied with.
            spend: The tokens and cost of the call.

        Returns:
            The call recorded.
        """
        call = ModelCall(model_id=model_id, message_id=message_id, spend=spend)
        self._calls.append(call)
        return call
