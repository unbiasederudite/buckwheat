# Architecture

This document describes the high-level architecture of `buckwheat`. The reasons for its main decisions are in the [decision records](adr/).

## Components

The main parts while your application runs, as a [C4](https://c4model.com/) component diagram. Solid arrows are main relationships; dotted ones apply only to compaction.

```mermaid
---
title: Component diagram for your application using buckwheat
---
flowchart TD
    accTitle: Component diagram for your application using buckwheat
    accDescr: How your code, the main parts of buckwheat and the model provider work together.

    subgraph Application["Your application [Container: Python]"]
        App["Your app code<br/>[Component: Python]<br/>Starts conversations"]
        Harness["Harness<br/>[Component: Python]<br/>Creates, gets and deletes Sessions"]
        Session["Session<br/>[Component: Python]<br/>Runs one conversation"]
        SessionStore["SessionStore<br/>[Component: Python plugin family]<br/>Stores conversations"]
        Compactor["Compactor<br/>[Component: Python plugin family]<br/>Shortens conversations"]
        Agent["Agent<br/>[Component: Python plugin family]<br/>Produces the response"]
        Tool["Tool<br/>[Component: Python plugin family]<br/>Does work a model asks for"]
        CompletionRunner["CompletionRunner<br/>[Component: Python]<br/>Calls a language model, records and limits a Turn's model calls"]
    end
    Provider["Model provider<br/>[Software System]<br/>Runs language models"]

    App -->|"creates, gets and deletes Sessions with"| Harness
    App -->|"sends messages to"| Session
    Harness -->|"creates"| Session
    Harness -->|"creates and looks up Sessions in"| SessionStore
    Session -->|"reads and writes the conversation in"| SessionStore
    Session -.->|"shortens the conversation with the Agent's"| Compactor
    Session -->|"runs"| Agent
    Session -->|"reads model calls from"| CompletionRunner
    Agent -->|"can call"| CompletionRunner
    Agent -->|"can call"| Tool
    Compactor -.->|"can call"| CompletionRunner
    CompletionRunner -->|"sends requests to<br/>[HTTP(S) for most providers, through LiteLLM]"| Provider
```

See [how to write plugins](plugins.md).

## One Turn

The main steps of a Turn with any plugins, as a C4 dynamic diagram. The calls made inside a plugin depend on that plugin. The component diagram gives each part's type. Numbers give the order. Solid arrows are calls or actions and dashed ones are replies; `opt` blocks are conditional, and `loop` blocks can repeat.

```mermaid
---
title: Dynamic diagram for one Turn in your application
---
sequenceDiagram
    accTitle: Dynamic diagram for one Turn in your application
    accDescr: How a Session compacts the conversation if needed, runs the Agent and saves the Turn with its spend.
    autonumber

    participant App as Your app code
    participant Session
    participant SessionStore
    participant Compactor
    participant Agent
    participant CompletionRunner
    participant Tool
    participant Provider as Model provider

    App->>Session: send a message
    Session->>Session: check the request
    Session->>SessionStore: claim Session and read its conversation
    SessionStore-->>Session: conversation
    opt Agent has a Compactor and it says compaction is needed
        Session->>Compactor: shorten conversation
        opt Compactor calls Model
            Compactor->>CompletionRunner: call
            CompletionRunner->>Provider: send a request
            Provider-->>CompletionRunner: response
            CompletionRunner->>CompletionRunner: record call
            CompletionRunner-->>Compactor: completion
        end
        Compactor-->>Session: shorter conversation with a compaction
        Session->>SessionStore: replace the conversation
    end
    Session->>Agent: run with messages, Model and Tools
    loop any number of times, as Agent decides
        opt Agent calls Model
            Agent->>CompletionRunner: call
            CompletionRunner->>Provider: send a request
            Provider-->>CompletionRunner: response
            CompletionRunner->>CompletionRunner: record call
            CompletionRunner-->>Agent: completion
        end
        opt Agent calls a Tool
            Agent->>Tool: call
            Tool-->>Agent: result
        end
    end
    Agent-->>Session: new messages
    Session->>CompletionRunner: read model calls
    CompletionRunner-->>Session: model calls
    Session->>SessionStore: save Turn with its spend, then release Session
    Session-->>App: completed Turn
```

For what happens when a Turn fails, see [Errors](usage.md#errors).

## Code map (`src/buckwheat/`)

| Part | Role |
|---|---|
| `__init__.py` | Public API |
| `harness.py` | Creating, getting and deleting Sessions |
| `session/` | The Session and its request rules; running, saving and compacting a Turn |
| `agents/`, `tools/`, `session_stores/`, `compactors/` | Plugin families: contract in `base.py`, built-ins beside it |
| `agents/langchain_adapter/` | What the LangGraph and LangChain Agents share: the chat model and the tool given to a graph, and running it |
| `plugin.py` | The Plugin base: settings checked when it is created |
| `model/` | The Model, the CompletionRunner that calls a Model and records each call, the translation to and from LiteLLM, and the record of calls it keeps, with their tokens and cost (`Spend`) |
| `message.py`, `turn.py`, `conversation.py` | Conversation |
| `exceptions.py`, `logs.py`, `tracing.py` | Errors, logging and tracing |
| `strict.py` | Base for the library's Pydantic models |

Rules for changing the code are in the [conventions](conventions.md).
