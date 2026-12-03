"""The SpendLedger."""

from buckwheat.spend import Spend


class SpendLedger:
    """A running record of the model calls and their Spend."""

    def __init__(self) -> None:
        """Create an empty SpendLedger."""
        # One entry per call, appended without a lock: parallel sync nodes use several threads.
        self._entries: list[tuple[str, Spend]] = []
        self._max_calls: int | None = None
        self._calls_before_limit = 0

    def limit_calls(self, max_calls: int | None) -> None:
        """Limit the number of further calls.

        Args:
            max_calls: The most further calls allowed; no limit if None.
        """
        self._max_calls = max_calls
        self._calls_before_limit = len(self._entries)

    @property
    def max_calls(self) -> int | None:
        """The limit on calls; None if there is no limit."""
        return self._max_calls

    @property
    def calls_left(self) -> int | None:
        """The calls left, negative if calls went over the limit; None if there is no limit."""
        if self._max_calls is None:
            return None
        return self._max_calls - (len(self._entries) - self._calls_before_limit)

    def record(self, answered_model_id: str, spend: Spend) -> None:
        """Record what one model call spent.

        Args:
            answered_model_id: The id of the model that answered.
            spend: The tokens and cost of the call.
        """
        self._entries.append((answered_model_id, spend))

    @property
    def spend(self) -> dict[str, Spend]:
        """The total spend, by the id of the model that answered."""
        totals: dict[str, Spend] = {}
        for answered_model_id, spend in self._entries:
            if answered_model_id in totals:
                totals[answered_model_id] = totals[answered_model_id] + spend
            else:
                totals[answered_model_id] = spend
        return totals

    @property
    def context_tokens(self) -> int | None:
        """The input and output tokens of the last call; None if there is none."""
        if not self._entries:
            return None
        usage = self._entries[-1][1].usage
        return usage.input_tokens + usage.output_tokens
