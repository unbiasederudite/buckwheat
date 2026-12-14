"""The ModelCall, the record of one model call."""

from buckwheat.model.spend import Spend
from buckwheat.strict import StrictModel


class ModelCall(StrictModel):
    """One model call: who responded, which Message it wrote and what it spent."""

    model_id: str
    """The id of the model that responded, without the provider, such as `gpt-4o`."""

    message_id: str
    """The id of the Message the model replied with."""

    spend: Spend
    """The tokens and cost of the call."""
