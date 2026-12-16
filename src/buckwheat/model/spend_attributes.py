"""The span attributes of a Spend."""

from opentelemetry.util.types import AttributeValue

from buckwheat.model.spend import Spend


def get_spend_attributes(spend: Spend) -> dict[str, AttributeValue]:
    """Get the span attributes of a Spend.

    Args:
        spend: The tokens and cost.

    Returns:
        The attributes; cache tokens, zero reasoning tokens and an unknown cost are left out.
    """
    attributes: dict[str, AttributeValue] = {
        "gen_ai.usage.input_tokens": spend.input_tokens,
        # OpenTelemetry counts the reasoning tokens as output tokens.
        "gen_ai.usage.output_tokens": spend.output_tokens + spend.reasoning_tokens,
    }
    if spend.reasoning_tokens:
        attributes["gen_ai.usage.reasoning.output_tokens"] = spend.reasoning_tokens
    if spend.cost_usd is not None:
        attributes["buckwheat.cost_usd"] = spend.cost_usd
    return attributes
