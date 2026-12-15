"""The printing that the runnable examples share."""

# A Turn holds everything that happened in it: the user's Message, the response Messages and the
# model calls. A model call names the Message it wrote, so each call is printed above its Message.

from buckwheat import Spend, ToolCallPart, ToolResultPart, Turn


def show(turn: Turn) -> None:
    """Print what happened in a Turn, step by step.

    Args:
        turn: The Turn.
    """
    calls = {call.message_id: call for call in turn.model_calls}
    print(f"\nTurn of {turn.agent_name}")
    print(f"You: {turn.user_message.text}")
    for message in turn.response_messages:
        if call := calls.get(message.id):
            print(f"\n  Model {call.model_id}  ({_describe(call.spend)})")
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                arguments = ", ".join(f"{name}={value!r}" for name, value in part.arguments.items())
                print(f"    calls tool:  {part.tool_name}({arguments})")
            elif isinstance(part, ToolResultPart):
                outcome = "tool failed: " if part.is_error else "tool result: "
                print(f"    {outcome}{part.text}")
            else:
                print(f"    says:        {part.text}")
    print(f"\n  Turn total: {_describe(turn.spend)}")


def show_total(spend: Spend) -> None:
    """Print what all Turns of a Session spent.

    Args:
        spend: The Spend of the Session.
    """
    print(f"\nSession total: {_describe(spend)}")


def _describe(spend: Spend) -> str:
    cost = "cost unknown" if spend.cost_usd is None else f"${spend.cost_usd:.6f}"
    return f"{spend.input_tokens} tokens in, {spend.output_tokens} out, {cost}"
