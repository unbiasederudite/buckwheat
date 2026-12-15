# Buckwheat

[![CI](https://github.com/unbiasederudite/buckwheat/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/unbiasederudite/buckwheat/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/buckwheat)](https://pypi.org/project/buckwheat/)

A multi-framework agent harness library for Python.

Buckwheat aims to provide one interface for using agents from different frameworks in one application. Currently, LangGraph and LangChain are supported.

The framework runs your agent. Buckwheat manages what's around it: models, tools, conversation history, compaction, limits, and token and cost tracking.

To set up an agent, you write its code and create its objects in Python. Through the same interface, you can have conversations and change the model or tools for each turn. You can also add your own agent frameworks, tools, session stores and compactors for Buckwheat to run.

**Status:** early development; anything can change before 1.0.0. See the [known limits](https://github.com/unbiasederudite/buckwheat/blob/main/docs/usage.md#known-limits).

## Requirements

- Python 3.13 or newer

## Install

Run one of these commands for your project.

With pip:

```bash
pip install "buckwheat[langgraph]"
```

With uv:

```bash
uv add "buckwheat[langgraph]"
```

For a LangChain Agent, install `buckwheat[langchain]` instead.

## Quick start

This walks through the [example](https://github.com/unbiasederudite/buckwheat/tree/main/examples/quick_start/): a LangGraph agent that uses a tool to tell you the time in Vienna, and a LangChain agent that answers a follow-up. You don't need to install Buckwheat first. You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) and an OpenAI API key. The example makes real calls, which may cost money, so your OpenAI balance should have at least a couple of cents.

1. **Get the code.** Clone the repository and install its dependencies:

   ```bash
   git clone https://github.com/unbiasederudite/buckwheat.git
   cd buckwheat
   uv sync --extra langchain
   ```

2. **The tool:** [tools.py](https://github.com/unbiasederudite/buckwheat/blob/main/examples/quick_start/tools.py) has `current_time`, a plain Python function. Its docstring and type hints tell the model how to use it.

3. **The graph:** [graph.py](https://github.com/unbiasederudite/buckwheat/blob/main/examples/quick_start/graph.py) is LangGraph code. Its `build_graph` function receives the chat model and the tools from Buckwheat and returns a graph that calls the model and runs the tools it asks for.

4. **The conversation:** [main.py](https://github.com/unbiasederudite/buckwheat/blob/main/examples/quick_start/main.py) connects everything in code:
   - a `Model`: the AI model to call
   - a `PythonTool`: the `current_time` function as a tool
   - a `LangGraphAgent`, which runs the graph, and a `LangChainAgent`, which needs no graph, each with instructions, the model, the tool and a limit on model calls
   - a `SummarizeCompactor`: when a conversation gets long, replaces older turns with a summary

   It creates a session in a `Harness` with an in-memory session store (conversations are kept only while the program runs). The LangGraph agent answers a question, and the LangChain agent answers a follow-up from the same conversation. It prints each turn step by step (the question, each model call with its tokens and cost, the tool calls and results, and the reply), then the session's total.

5. **Run it.** Create your `.env` file:

   ```bash
   cp .env.example .env
   ```

   Add your key after `OPENAI_API_KEY=` in `.env`, then run:

   ```bash
   uv run --env-file .env python -m examples.quick_start.main
   ```

**Next steps:**

- [Run the second example](https://github.com/unbiasederudite/buckwheat/tree/main/examples/static_and_dynamic/), a calculator whose graph has its own model and tools next to the ones of each turn: `uv run --env-file .env python -m examples.static_and_dynamic.main`
- [Choose a different model or tools for each turn](https://github.com/unbiasederudite/buckwheat/blob/main/docs/usage.md#conversations)
- [Add your own agent framework, tools, session store or compactor](https://github.com/unbiasederudite/buckwheat/blob/main/docs/plugins.md)

## Documentation

- [Usage](https://github.com/unbiasederudite/buckwheat/blob/main/docs/usage.md): how to use the library, its settings, what can go wrong and what it can't do yet
- [API reference](https://unbiasederudite.github.io/buckwheat/): the public classes and functions, generated from the code
- [Plugins](https://github.com/unbiasederudite/buckwheat/blob/main/docs/plugins.md): how to write your own agent, tool, session store or compactor
- [Architecture](https://github.com/unbiasederudite/buckwheat/blob/main/docs/architecture.md): the main parts and how they work together
- [Conventions](https://github.com/unbiasederudite/buckwheat/blob/main/docs/conventions.md): rules to follow when you change the code
- [Changelog](https://github.com/unbiasederudite/buckwheat/blob/main/CHANGELOG.md): what is new or changed in each version

## Development

You also need [uv](https://docs.astral.sh/uv/) and [make](https://www.gnu.org/software/make/).

```bash
make setup    # install dependencies and Git hooks
make          # lint, type check and test offline
make docs     # build the API reference; open site/index.html
make live     # real OpenAI model calls (may cost money); needs .env, see Quick start
```
