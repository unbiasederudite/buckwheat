"""The ModelCallBudget, the limit on further model calls."""

from buckwheat.exceptions import ModelFailedError
from buckwheat.model.model_call_ledger import ModelCallLedger


class ModelCallBudget:
    """The limit on further calls to a ModelCallLedger, counted from when the budget is made."""

    def __init__(self, ledger: ModelCallLedger, max_calls: int) -> None:
        """Create a ModelCallBudget that starts now.

        Args:
            ledger: The record of calls to watch; the calls in it now are not counted.
            max_calls: The most further calls allowed.
        """
        self._ledger = ledger
        self._max_calls = max_calls
        self._baseline_calls = len(ledger)

    def check(self) -> None:
        """Refuse a further call if the budget is used up.

        Raises:
            ModelFailedError: If the budget is used up.
        """
        calls_made = len(self._ledger) - self._baseline_calls
        if calls_made >= self._max_calls:
            msg = (
                f"Cannot call model: {calls_made} calls made, "
                f"the limit is {self._max_calls} ('max_model_calls')"
            )
            raise ModelFailedError(msg)
