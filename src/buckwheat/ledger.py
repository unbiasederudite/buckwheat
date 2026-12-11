"""The SpendLedger."""

from buckwheat.spend import ModelCall, Spend


class SpendLedger:
    """A running record of the model calls and their Spend."""

    def __init__(self) -> None:
        """Create an empty SpendLedger."""
        # One entry per call, appended without a lock: parallel sync nodes use several threads.
        self._calls: list[ModelCall] = []
        self._max_calls: int | None = None
        self._calls_before_limit = 0

    def limit_calls(self, max_calls: int | None) -> None:
        """Limit the number of further calls.

        Args:
            max_calls: The most further calls allowed; no limit if None.
        """
        self._max_calls = max_calls
        self._calls_before_limit = len(self._calls)

    @property
    def max_calls(self) -> int | None:
        """The limit on calls; None if there is no limit."""
        return self._max_calls

    @property
    def calls_left(self) -> int | None:
        """The calls left, negative if calls went over the limit; None if there is no limit."""
        if self._max_calls is None:
            return None
        return self._max_calls - (len(self._calls) - self._calls_before_limit)

    def record(self, answered_model_id: str, message_id: str, spend: Spend) -> None:
        """Record what one model call spent.

        Args:
            answered_model_id: The id of the model that answered.
            message_id: The id of the reply.
            spend: The tokens and cost of the call.
        """
        call = ModelCall(model_id=answered_model_id, message_id=message_id, spend=spend)
        self._calls.append(call)

    @property
    def model_calls(self) -> list[ModelCall]:
        """The calls recorded, in order."""
        return list(self._calls)

    @property
    def spend(self) -> Spend:
        """The tokens and cost of all the calls."""
        return sum((call.spend for call in self.model_calls), Spend())
