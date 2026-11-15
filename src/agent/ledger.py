"""What a Turn has spent so far."""

from agent.spend import Spend


class SpendLedger:
    """The tokens and cost of a Turn's model calls, recorded as each call finishes."""

    def __init__(self) -> None:
        """Create an empty SpendLedger."""
        # One entry per call, appended without a lock: parallel sync nodes use several threads.
        self._entries: list[tuple[str, Spend]] = []
        self._max_calls: int | None = None
        self._calls_before_limit = 0

    def limit_calls(self, max_calls: int | None) -> None:
        """Allow only so many more calls: the ones recorded before this are not counted.

        Args:
            max_calls: The most calls that may be recorded from now on; no limit if None.
        """
        self._max_calls = max_calls
        self._calls_before_limit = len(self._entries)

    @property
    def max_calls(self) -> int | None:
        """The most calls allowed since the limit was given; None if there is no limit."""
        return self._max_calls

    @property
    def calls_left(self) -> int | None:
        """How many more calls the limit allows; None if there is no limit."""
        if self._max_calls is None:
            return None
        return self._max_calls - (len(self._entries) - self._calls_before_limit)

    def record(self, answered_model_id: str, spend: Spend) -> None:
        """Record what one model call spent.

        Args:
            answered_model_id: Name of the model that answered the call.
            spend: The tokens the call consumed and their cost.
        """
        self._entries.append((answered_model_id, spend))

    @property
    def spend(self) -> dict[str, Spend]:
        """Everything recorded so far, summed by the id of the model that answered."""
        totals: dict[str, Spend] = {}
        for answered_model_id, spend in self._entries:
            if answered_model_id in totals:
                totals[answered_model_id] = totals[answered_model_id] + spend
            else:
                totals[answered_model_id] = spend
        return totals

    @property
    def context_tokens(self) -> int | None:
        """The tokens in and out of the last call recorded, or None if there is none."""
        if not self._entries:
            return None
        usage = self._entries[-1][1].usage
        return usage.input_tokens + usage.output_tokens
