"""What a Turn has spent so far."""

from agent.spend import Spend


class SpendLedger:
    """The tokens and cost of a Turn's model calls, recorded as each call finishes."""

    def __init__(self) -> None:
        """Create an empty SpendLedger."""
        # One entry per call, appended without a lock: parallel sync nodes use several threads.
        self._entries: list[tuple[str, Spend]] = []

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
