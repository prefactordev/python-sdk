"""Apply tool descriptions stored in Prefactor to LangChain tools."""

from __future__ import annotations

import copy
import logging
import typing
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import FILTERED_ARGS, BaseTool, create_schema_from_function
from prefactor_core import ToolDescription
from pydantic import BaseModel, create_model

logger = logging.getLogger("prefactor_langchain.tool_descriptions")


def apply_tool_descriptions(
    tools: Sequence[Any],
    descriptions: Mapping[str, ToolDescription],
) -> list[Any]:
    """Return copies of LangChain tools with stored descriptions applied.

    Tools are matched by name. The tool's description and the descriptions of
    its top-level parameters come from ``descriptions``; anything without a
    stored description keeps the description in code. Each tool keeps its own
    args schema, so validators, defaults and constraints still apply to tool
    input. The tools passed in are not changed.

    Items that aren't LangChain ``BaseTool`` objects, such as plain functions,
    are returned as they are.

    Args:
        tools: LangChain tools.
        descriptions: Stored tool descriptions keyed by tool name.

    Returns:
        A new list of tools, in the same order.
    """
    result: list[Any] = []
    for tool in tools:
        stored = descriptions.get(tool.name) if isinstance(tool, BaseTool) else None
        result.append(tool if stored is None else _apply(tool, stored))
    return result


def _apply(tool: BaseTool, stored: ToolDescription) -> BaseTool:
    update: dict[str, Any] = {}
    if stored.description is not None:
        update["description"] = stored.description

    if stored.parameters:
        args_schema: Any = tool.args_schema
        if args_schema is None:
            # A BaseTool subclass without an args_schema has its schema
            # inferred from ``_run``; describe a copy of that schema.
            args_schema = _inferred_args_schema(tool)
        if isinstance(args_schema, type) and issubclass(args_schema, BaseModel):
            update["args_schema"] = _describe_model(args_schema, stored.parameters)
        elif isinstance(args_schema, dict):
            update["args_schema"] = _describe_json_schema(
                args_schema, stored.parameters
            )
        else:
            logger.warning(
                "Tool %s has no args schema, so its stored parameter "
                "descriptions were not applied",
                tool.name,
            )

    return tool.model_copy(update=update) if update else tool


def _inferred_args_schema(tool: BaseTool) -> Any:
    """Return the schema inferred from ``_run``, without runtime-only arguments.

    LangChain passes a ``RunnableConfig`` argument to ``_run`` itself, but the
    inferred schema still lists it as required. Once that schema is the
    tool's ``args_schema``, LangChain validates input against it before
    passing the config, so the call would fail. Leave those arguments out.
    ``run_manager`` and ``callbacks`` are already left out of the inferred
    schema. Arguments marked ``InjectedToolArg`` stay in, because LangChain
    only passes on input fields that are in the schema.
    """
    schema = tool.get_input_schema()
    fields = getattr(schema, "model_fields", None)
    if not isinstance(fields, Mapping):
        return schema

    config_args = [name for name in _runnable_config_args(tool) if name in fields]
    if not config_args:
        return schema
    return create_schema_from_function(
        tool.name,
        tool._run,
        filter_args=[*FILTERED_ARGS, *config_args],
    )


def _runnable_config_args(tool: BaseTool) -> set[str]:
    """Names of the ``RunnableConfig`` arguments LangChain passes the tool."""
    names: set[str] = set()
    for method in (tool._run, tool._arun):
        try:
            hints = typing.get_type_hints(method)
        except Exception:
            continue
        names.update(name for name, hint in hints.items() if hint is RunnableConfig)
    return names


def _describe_model(
    schema: type[BaseModel], parameters: Mapping[str, str]
) -> type[BaseModel]:
    """Subclass ``schema`` with new descriptions on the named fields.

    Subclassing keeps the original fields, validators and configuration.
    """
    fields: dict[str, Any] = {}
    for name, field_info in schema.model_fields.items():
        description = parameters.get(name)
        if description is None:
            continue
        described = copy.copy(field_info)
        described.description = description
        fields[name] = (field_info.annotation, described)

    if not fields:
        return schema

    return create_model(
        schema.__name__,
        __base__=schema,
        __module__=schema.__module__,
        **fields,
    )


def _describe_json_schema(
    schema: dict[str, Any], parameters: Mapping[str, str]
) -> dict[str, Any]:
    """Copy stored descriptions onto the matching top-level properties."""
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return schema

    described: dict[str, Any] = {}
    for name, value in properties.items():
        description = parameters.get(name)
        if isinstance(value, dict) and description is not None:
            described[name] = {**value, "description": description}
        else:
            described[name] = value
    return {**schema, "properties": described}


__all__ = ["apply_tool_descriptions"]
