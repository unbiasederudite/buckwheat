"""A local OpenAI-compatible server that plays back scripted replies, for end-to-end tests."""

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Self


@dataclass
class Reply:
    """What the provider sends for one request."""

    body: dict[str, Any] | None = None
    status: int = 200
    raw: bytes | None = None
    delay: float = 0.0


def _completion(message: dict[str, Any], finish_reason: str, **fields: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl-scripted",
        "object": "chat.completion",
        "created": 1,
        "model": fields.get("model", "gpt-4o-mini-2024-07-18"),
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    }
    if "usage" in fields:
        body["usage"] = fields["usage"]
    else:
        prompt = fields.get("prompt_tokens", 7)
        completion = fields.get("completion_tokens", 3)
        body["usage"] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
    return body


def text_reply(
    text: str | None, *, delay: float = 0.0, finish: str = "stop", **fields: Any
) -> Reply:
    """Make a reply with text."""
    message = {"role": "assistant", "content": text}
    return Reply(body=_completion(message, finish, **fields), delay=delay)


def tool_reply(
    *calls: tuple[str, str, str],
    text: str | None = None,
    delay: float = 0.0,
    finish: str = "tool_calls",
    **fields: Any,
) -> Reply:
    """Make a reply that asks for tools; each call is (id, name, arguments as JSON text)."""
    tool_calls = [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        for call_id, name, arguments in calls
    ]
    message = {"role": "assistant", "content": text, "tool_calls": tool_calls}
    return Reply(body=_completion(message, finish, **fields), delay=delay)


def error_reply(status: int, message: str = "scripted failure") -> Reply:
    """Make an HTTP error in the shape OpenAI uses."""
    return Reply(
        body={"error": {"message": message, "type": "scripted", "code": None}}, status=status
    )


@dataclass
class ScriptedProvider:
    """Plays the replies in order, one per request, and records the request bodies."""

    replies: list[Reply]
    # When given, it decides each reply from the request instead of the list.
    responder: Callable[[dict[str, Any]], Reply] | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)
    unscripted_requests: int = 0
    url: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _server: HTTPServer | None = None

    def start(self) -> Self:
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                with provider._lock:
                    provider.requests.append(request)
                    if provider.responder is not None:
                        reply = provider.responder(request)
                    elif provider.replies:
                        reply = provider.replies.pop(0)
                    else:
                        provider.unscripted_requests += 1
                        reply = error_reply(500, "the script has no more replies")
                time.sleep(reply.delay)
                data = reply.raw if reply.raw is not None else json.dumps(reply.body).encode()
                try:
                    self.send_response(reply.status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The client gave up (timeout or cancel) before the reply was ready.

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        return self

    def close(self) -> None:
        """Stop the server."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
