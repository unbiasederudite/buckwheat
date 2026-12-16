---
status: accepted
---

# Tracing is OpenTelemetry, with no chat text

The library makes its spans with `opentelemetry-api`, a normal dependency, and names them after OpenTelemetry's GenAI conventions. The API does nothing until an application sets up the OpenTelemetry SDK, which also chooses where traces go, so the library needs no setting and no tracing interface of its own.

A span holds ids, names and numbers. It holds no instructions, messages, tool arguments or results, and no error message or traceback, which can contain them: an error is only its class. This is the same line the log fields draw. The library adds no trace ids to its logs: it writes each log while its span is current, and OpenTelemetry's logging instrumentation adds the ids.

The costs: the GenAI conventions are still in development, so names may change; an application that wants chat text in its traces cannot get it from these spans; and another instrumentation of LiteLLM or LangChain can duplicate some of them. We did not use `opentelemetry-util-genai`, which was in beta, brought more packages and, used as a context manager, put error messages on spans.
