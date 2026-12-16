"""The Tool that runs a Python function."""

import asyncio
import inspect
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints, override

from pydantic import (
    BaseModel,
    Field,
    PydanticSchemaGenerationError,
    ValidationError,
    create_model,
    model_validator,
)
from pydantic.errors import PydanticInvalidForJsonSchema
from pydantic_core import to_json

from buckwheat.exceptions import ToolFailedError
from buckwheat.model.tool_definition import TOOL_NAME_PATTERN
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool


class PythonTool(Tool):
    """A Tool that runs a Python function."""

    function: Callable[..., Any]
    """The function the Tool runs."""

    name: str = Field(default="", min_length=1, pattern=TOOL_NAME_PATTERN, validate_default=True)
    """The name a model calls the Tool by; the name of the function if not set."""

    @model_validator(mode="before")
    @classmethod
    def _name_after_function(cls, data: Any) -> Any:
        # A Tool without a name is named after its function.
        if not isinstance(data, dict) or "name" in data:
            return data
        function_name = getattr(data.get("function"), "__name__", None)
        return data if function_name is None else {**data, "name": function_name}

    @property
    @override
    def description(self) -> str:
        docstring = inspect.getdoc(self.function) or ""
        return " ".join(docstring.partition("\n\n")[0].split())

    @property
    @override
    def input_schema(self) -> dict[str, Any]:
        return self._build_schema()

    @override
    def check_setup(self) -> None:
        """Check that the function can be used as a Tool, such as that it has a docstring.

        Raises:
            ValueError: If the function cannot be used as a Tool.
        """
        self._build_schema()
        if not self.description:
            msg = f"Invalid 'function': {self._function_name!r} has no docstring"
            raise ValueError(msg)

    @override
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        function = self.function
        arguments_model = self._build_arguments_model()
        try:
            parsed_arguments = arguments_model.model_validate(arguments)
        except ValidationError as error:
            msg = f"Cannot run tool: invalid arguments\n{error}"
            raise ToolFailedError(msg) from error
        except Exception as error:  # A check of an argument type crashed.
            msg = "Cannot run tool"
            raise ToolFailedError(msg) from error
        keyword_arguments = {
            parameter_name: getattr(parsed_arguments, parameter_name)
            for parameter_name in arguments_model.model_fields
        }
        try:
            result = await asyncio.to_thread(function, **keyword_arguments)
            if inspect.isawaitable(result):
                result = await result
            return result if isinstance(result, str) else to_json(result).decode()
        except ToolFailedError:
            raise  # The function's own message for the model.
        except Exception as error:
            # Not even the type: the model must not see text that may hold secrets.
            msg = "Cannot run tool"
            raise ToolFailedError(msg) from error

    @property
    def _function_name(self) -> str:
        # For messages. Never the repr of the function, which can show the values it holds.
        named = self.function if hasattr(self.function, "__qualname__") else type(self.function)
        return f"{named.__module__}.{named.__qualname__}"

    def _check_function_kind(self) -> None:
        if not inspect.isroutine(self.function):
            msg = f"Invalid 'function': {self._function_name!r} must be a function"
            raise ValueError(msg)
        unwrapped = inspect.unwrap(self.function)  # A decorator can hide a generator.
        if inspect.isgeneratorfunction(unwrapped) or inspect.isasyncgenfunction(unwrapped):
            msg = f"Invalid 'function': {self._function_name!r} cannot be a generator"
            raise ValueError(msg)

    def _build_schema(self) -> dict[str, Any]:
        try:
            return self._build_arguments_model().model_json_schema()
        except PydanticInvalidForJsonSchema as error:
            msg = f"Invalid 'function': {self._function_name!r} has a parameter with no JSON schema"
            raise ValueError(msg) from error

    def _build_arguments_model(self) -> type[BaseModel]:
        self._check_function_kind()
        function = self.function
        try:
            type_hints = get_type_hints(function, include_extras=True)
            parameters = inspect.signature(function).parameters
        except Exception as error:
            msg = (
                f"Invalid 'function': cannot read the signature or type hints of "
                f"{self._function_name!r}"
            )
            raise ValueError(msg) from error
        field_definitions: dict[str, Any] = {}
        for parameter_name, parameter in parameters.items():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                msg = (
                    f"Invalid 'function': parameter {parameter_name!r} of "
                    f"{self._function_name!r} must be a named parameter"
                )
                raise ValueError(msg)
            # `self` is taken by the method that runs a LangChain tool.
            if (
                parameter_name.startswith("_")
                or parameter_name == "self"
                or hasattr(StrictModel, parameter_name)
            ):
                msg = (
                    f"Invalid 'function': parameter {parameter_name!r} of "
                    f"{self._function_name!r} has a reserved name"
                )
                raise ValueError(msg)
            if parameter_name not in type_hints:
                msg = (
                    f"Invalid 'function': parameter {parameter_name!r} of "
                    f"{self._function_name!r} has no type hint"
                )
                raise ValueError(msg)
            default = ... if parameter.default is parameter.empty else parameter.default
            field_definitions[parameter_name] = (type_hints[parameter_name], default)
        try:
            return create_model(function.__name__, __base__=StrictModel, **field_definitions)
        except PydanticSchemaGenerationError as error:
            msg = (
                f"Invalid 'function': parameter types of {self._function_name!r} are not supported"
            )
            raise ValueError(msg) from error
