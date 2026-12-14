---
status: accepted
---

# The library has no configuration

This replaces the configuration file and the `module:function` text of [0005](0005-objects-over-names.md).

The library has no configuration file, no `load_config`, no `build_harness`, no plugin registry and no `type` names. You create the objects in code and pass them to a `Harness`.

We chose this because reading a file is the concern of an application, not of a library: where it lives, its format, environment variables, secrets and reloading differ for every application. Two ways to set the same thing also doubled the code, the tests and the error messages. The objects of 0005 already worked without a file.

The cost is that an application that wants a file writes the few lines that build the objects from it. A later application, such as a command-line tool or a server, can bring its own format.

For the same reason a function is given as the function itself, not as a `module:name` text, which only a file needed. The formatters, the `startup` log event and `SettingError` are gone too: how a log is written is the application's choice, `startup` listed what a file declared, and a plain `ValueError` is enough for a wrong setting.
