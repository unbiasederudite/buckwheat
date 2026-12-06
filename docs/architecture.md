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
        Harness["Harness<br/>[Component: Python]<br/>Creates and gets Sessions"]
        Session["Session<br/>[Component: Python]<br/>Runs one conversation"]
        Memory["Memory<br/>[Component: Python plugin family]<br/>Stores Turns"]
        Compaction["Compaction<br/>[Component: Python plugin family]<br/>Shortens history"]
        Agent["Agent<br/>[Component: Python plugin family]<br/>Produces the response"]
        Tool["Tool<br/>[Component: Python plugin family]<br/>Does work a model asks for"]
        Model["Model<br/>[Component: Python]<br/>Calls a language model"]
        SpendLedger["SpendLedger<br/>[Component: Python]<br/>Tracks a Turn's spend"]
    end
    Provider["Model provider<br/>[Software System]<br/>Runs language models"]

    App -->|"creates and gets Sessions with"| Harness
    App -->|"sends messages to"| Session
    Harness -->|"creates"| Session
    Harness -->|"creates and looks up Sessions in"| Memory
    Session -->|"reads and writes Turns in"| Memory
    Session -.->|"shortens history with"| Compaction
    Session -->|"runs"| Agent
    Session -->|"reads spend from"| SpendLedger
    Agent -->|"can call"| Model
    Agent -->|"can call"| Tool
    Compaction -.->|"can call"| Model
    Model -->|"records spend in"| SpendLedger
    Model -->|"sends requests to<br/>[HTTP(S) for most providers, through LiteLLM]"| Provider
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
    accDescr: How a Session compacts history if needed, runs the Agent and saves the Turn with its spend.
    autonumber

    participant App as Your app code
    participant Session
    participant Memory
    participant Compaction
    participant Agent
    participant Model
    participant Tool
    participant SpendLedger
    participant Provider as Model provider

    App->>Session: send a message
    Session->>Session: check the request
    Session->>Memory: claim Session and read its Turns
    Memory-->>Session: Turns
    opt Compaction is configured and says it is needed
        Session->>Compaction: shorten history
        opt Compaction calls Model
            Compaction->>Model: call
            Model->>Provider: send a request
            Provider-->>Model: reply
            Model->>SpendLedger: record spend
            Model-->>Compaction: reply
        end
        Compaction-->>Session: new list of Turns
        Session->>Memory: replace all Turns
    end
    Session->>Agent: run with history, Model and Tools
    loop any number of times, as Agent decides
        opt Agent calls Model
            Agent->>Model: call
            Model->>Provider: send a request
            Provider-->>Model: reply
            Model->>SpendLedger: record spend
            Model-->>Agent: reply
        end
        opt Agent calls a Tool
            Agent->>Tool: call
            Tool-->>Agent: result
        end
    end
    Agent-->>Session: new messages
    Session->>SpendLedger: read spend
    SpendLedger-->>Session: spend
    Session->>Memory: save Turn with its spend, then release Session
    Session-->>App: completed Turn
```

For what happens when a Turn fails, see [Errors](usage.md#errors).

## Code map (`src/buckwheat/`)

| Part | Role |
|---|---|
| `__init__.py` | Public API |
| `config.py`, `bootstrap.py` | Configuration and startup |
| `harness.py`, `session.py` | Sessions and request rules |
| `turn_runner.py`, `turn_saver.py`, `compactor.py` | Running, storing and compacting a Turn |
| `agents/`, `tools/`, `memory/`, `compaction/` | Plugin families: contract in `base.py`, built-ins beside it |
| `plugin.py`, `loader.py` | Class selection and code loading |
| `model.py` | Model calls |
| `messages.py`, `turn.py` | History |
| `ledger.py`, `spend.py`, `usage.py`, `cost.py` | Spend |
| `exceptions.py`, `logs.py` | Errors and logging |
| `strict.py` | Base for the library's Pydantic models |

Rules for changing the code are in the [conventions](conventions.md).
