"""A provider that behaves like a real one, and the checks on what it is sent and what it bills."""

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from fakes import SUMMARY_INSTRUCTIONS
from scripted_provider import Reply, ScriptedProvider, error_reply, text_reply, tool_reply


def count_tokens(text: str) -> int:
    """Count tokens as a stand-in tokenizer: four characters to a token."""
    return max(1, len(text) // 4)


def request_tokens(request: dict[str, Any]) -> int:
    """Count what a real provider would for a request: messages, tool calls and tool schemas."""
    total = 0
    for message in request["messages"]:
        total += 4 + count_tokens(message.get("content") or "")
        for call in message.get("tool_calls") or []:
            total += 4 + count_tokens(call["function"]["arguments"])
    if request.get("tools"):
        total += count_tokens(json.dumps(request["tools"]))
    return total


def wire_problems(request: dict[str, Any]) -> list[str]:
    """List what a strict provider would refuse in the messages of a request."""
    messages = request["messages"]
    roles = [message["role"] for message in messages]
    problems = []
    if roles[0] != "system" or "system" in roles[1:]:
        problems.append("the system message is not first and alone")
    if len(roles) < 2 or roles[1] != "user":
        problems.append("the first message after the system one is not from the user")
    if roles[-1] not in ("user", "tool"):
        problems.append("the request ends with a message the model should not answer")
    problems.extend(
        f"two {before} messages in a row"
        for before, after in pairwise(roles)
        if before == after and before in ("user", "assistant")
    )
    pending: list[str] = []
    for message in messages:
        if message["role"] == "tool":
            if not pending or message["tool_call_id"] != pending[0]:
                problems.append("a tool result with no matching tool call")
            else:
                pending.pop(0)
        else:
            if pending:
                problems.append("tool calls without their results")
            pending = [call["id"] for call in message.get("tool_calls") or []]
    if pending:
        problems.append("the request ends with unanswered tool calls")
    return problems


@dataclass
class SmartProvider:
    """A scripted provider whose replies follow the request, like a real model's would.

    Markers in the last user message steer it: `<fail>` (HTTP 500), `<cut>` (cut off),
    `<filter>` (withheld), `<chain:R:N>` (R tool rounds, each result of 2N characters).
    """

    windows: dict[str, int]
    summary_instructions: str
    rng: random.Random
    summary_failure_rate: float = 0.0
    summary_text: str = "SUMMARY " + "s" * 40
    summary_delay: float = 0.0
    billed: list[tuple[int, int]] = field(default_factory=list)
    overflows: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    summary_requests: int = 0
    counter: int = 0
    stats: Counter[str] = field(default_factory=Counter)
    scripted: ScriptedProvider = field(init=False)

    def __post_init__(self) -> None:
        self.scripted = ScriptedProvider([], responder=self.respond).start()

    def close(self) -> None:
        """Stop the server."""
        self.scripted.close()

    @property
    def requests(self) -> list[dict[str, Any]]:
        """Every request received."""
        return self.scripted.requests

    def respond(self, request: dict[str, Any]) -> Reply:
        """Decide the reply to one request."""
        self.problems.extend(wire_problems(request))
        messages = request["messages"]
        prompt = request_tokens(request)
        window = self.windows[request["model"]]
        if prompt > window:
            self.overflows.append(prompt)
            text = (
                f"This model's maximum context length is {window} tokens. "
                f"However, your messages resulted in {prompt} tokens."
            )
            body = {"message": text, "type": "invalid_request_error", "param": "messages"}
            return Reply(status=400, body={"error": {**body, "code": "context_length_exceeded"}})
        if messages[0]["content"] == self.summary_instructions:
            self.summary_requests += 1
            if self.rng.random() < self.summary_failure_rate:
                return error_reply(500, "the summarizer is down")
            return self._text(prompt, self.summary_text, delay=self.summary_delay)
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        if "<fail>" in last_user:
            return error_reply(500, "scripted failure")
        if "<cut>" in last_user:
            return self._text(prompt, "half an answ", finish="length")
        if "<filter>" in last_user:
            return self._text(prompt, "I cannot help", finish="content_filter")
        chain = re.search(r"<chain:(\d+):(\d+)>", last_user)
        if chain and request.get("tools"):
            rounds_done = 0
            for message in reversed(messages):
                if message["role"] == "user":
                    break
                rounds_done += message["role"] == "tool"
            if rounds_done < int(chain[1]):
                self.counter += 1
                arguments = json.dumps({"text": "ab", "times": int(chain[2])})
                completion = count_tokens(arguments) + 4
                self._bill(prompt, completion)
                call = (f"call_{self.counter}", "repeat", arguments)
                return tool_reply(call, prompt_tokens=prompt, completion_tokens=completion)
        return self._text(prompt, "answer " + "a" * (len(last_user) % 30))

    def _text(self, prompt: int, text: str, finish: str = "stop", delay: float = 0.0) -> Reply:
        completion = count_tokens(text) + 1
        self._bill(prompt, completion)
        return text_reply(
            text, finish=finish, delay=delay, prompt_tokens=prompt, completion_tokens=completion
        )

    def _bill(self, prompt: int, completion: int) -> None:
        self.billed.append((prompt, completion))


def provider_for(small: int, large: int, **fields: Any) -> SmartProvider:
    windows = {"gpt-4o-mini": small, "gpt-4o": large}
    return SmartProvider(windows, SUMMARY_INSTRUCTIONS, random.Random(0), **fields)  # noqa: S311
