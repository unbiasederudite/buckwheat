"""A Framework that makes one chat completion call per Turn, with no agent library."""

import litellm

from agent.agent import Agent
from agent.frameworks.base import FrameworkResult, framework_registry
from agent.messages import Message, TextPart
from agent.model import Model
from agent.usage import Usage


@framework_registry.register("completion")
class CompletionFramework:
    """Sends the Agent's instructions and the history to the Model and returns its reply."""

    async def run(self, agent: Agent, model: Model, history: list[Message]) -> FrameworkResult:
        """Call the Model once.

        Args:
            agent: The Agent whose instructions become the system message.
            model: The Model to call.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The Model's reply and the tokens it used.
        """
        completion = await litellm.acompletion(
            model=model.litellm_model_id,
            messages=[
                {"role": "system", "content": agent.instructions},
                *({"role": message.role, "content": _text(message)} for message in history),
            ],
            **model.litellm_params,
        )
        assistant_message = Message(
            role="assistant", parts=[TextPart(text=completion.choices[0].message.content)]
        )
        prompt_tokens_details = completion.usage.prompt_tokens_details
        cache_read = prompt_tokens_details.cached_tokens if prompt_tokens_details else None
        # Some providers send no write count, and then LiteLLM deletes the attribute.
        cache_write = getattr(prompt_tokens_details, "cache_write_tokens", None)
        usage = Usage(
            input_tokens=completion.usage.prompt_tokens,
            output_tokens=completion.usage.completion_tokens,
            cache_read_input_tokens=cache_read or 0,
            cache_write_input_tokens=cache_write or 0,
        )
        return FrameworkResult(response_messages=[assistant_message], usage=usage)


def _text(message: Message) -> str:
    return "".join(part.text for part in message.parts)
