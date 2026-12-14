"""A local OpenAI-compatible server that plays back scripted replies, for end-to-end tests."""

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any, Self


@dataclass
class Reply:
    """What the provider sends for one request."""

    body: dict[str, Any] | None = None
    status: int = 200
    raw: bytes | None = None
    delay: float = 0.0
    # Wait for `ScriptedProvider.release()` before sending: late on any machine.
    hold: bool = False


OMITTED = object()  # for `model`: a reply that names no model


def _completion(
    message: dict[str, Any],
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    model: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl-scripted",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    }
    body["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if model is OMITTED:
        del body["model"]
    return body


def text_reply(
    text: str | None,
    *,
    delay: float = 0.0,
    hold: bool = False,
    finish: str = "stop",
    prompt_tokens: int = 7,
    completion_tokens: int = 3,
    model: Any = "gpt-4o-mini-2024-07-18",
) -> Reply:
    """Make a reply with text; `model` is the model it names, or OMITTED to name none."""
    message = {"role": "assistant", "content": text}
    body = _completion(message, finish, prompt_tokens, completion_tokens, model)
    return Reply(body=body, delay=delay, hold=hold)


def tool_reply(
    *calls: tuple[str, str, str],
    delay: float = 0.0,
    hold: bool = False,
    finish: str = "tool_calls",
    prompt_tokens: int = 7,
    completion_tokens: int = 3,
) -> Reply:
    """Make a reply that asks for tools; each call is (id, name, arguments as JSON text)."""
    tool_calls = [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        for call_id, name, arguments in calls
    ]
    message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    body = _completion(message, finish, prompt_tokens, completion_tokens, "gpt-4o-mini-2024-07-18")
    return Reply(body=body, delay=delay, hold=hold)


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
    wrong_path_requests: int = 0
    url: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _released: threading.Event = field(default_factory=threading.Event)
    _server: HTTPServer | None = None

    def start(self) -> Self:
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                with provider._lock:
                    if self.path != "/v1/chat/completions":
                        provider.wrong_path_requests += 1
                        reply = error_reply(404, f"unexpected path {self.path}")
                    else:
                        provider.requests.append(request)
                        if provider.responder is not None:
                            reply = provider.responder(request)
                        elif provider.replies:
                            reply = provider.replies.pop(0)
                        else:
                            provider.unscripted_requests += 1
                            reply = error_reply(500, "the script has no more replies")
                time.sleep(reply.delay)
                if reply.hold:
                    provider._released.wait(timeout=30)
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

    def release(self) -> None:
        """Send the replies that are held, and every one that comes."""
        self._released.set()

    def close(self) -> None:
        """Stop the server."""
        self.release()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
