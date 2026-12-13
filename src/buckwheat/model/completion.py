"""The Completion."""

from dataclasses import dataclass

from buckwheat.message import Message
from buckwheat.model.model_call import ModelCall


@dataclass(frozen=True)
class Completion:
    """What one call returned."""

    message: Message
    """The assistant Message the model wrote."""

    call: ModelCall
    """The model call that wrote it."""
