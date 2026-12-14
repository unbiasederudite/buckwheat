---
status: accepted, in part replaced by 0007
---

# Objects hold the objects they use, not their names

The configuration file and the `module:function` text that this record describes were removed later: see [0007](0007-no-configuration-in-the-library.md).

An Agent holds its `Model` and `Tools`, a Compactor holds its `Model`, a `Harness` takes its Agents, and `run_turn` takes a `Model` and `Tool`s. Names appear only in the configuration file and in stored data, such as the Agent name a stored Turn keeps. `Config` turns the names of a file into objects when it loads.

We chose this because a library user can build and test the objects in code, without a file or a registry that maps names to objects, and a wrong object is a type error instead of an unknown name found at the first Turn.

## Considered Options

- **Keep names and look them up in the Harness**: a configuration file maps directly to the objects, but every caller has to know which names exist, and the Harness and Session need name tables and the errors for unknown names.
- **Two classes for each plugin, one for the file entry and one for the running object**: the file would stay pure data, but every plugin would be written twice. A plugin stays one Pydantic class that is both.

## Consequences

- A Tool and an Agent have a required `name`. In a file it is the key of the entry, and an entry can't set it.
- Tool names must differ within an Agent and within a Turn, because a model calls a Tool by name.
- `run_turn` can't refuse an unknown Agent, Model or Tool: any object it gets is allowed.
- A function can be given directly (`PythonTool(function=fn)`, `LangGraphAgent(entrypoint=fn)`) or as `module:function` text, which the file uses.
