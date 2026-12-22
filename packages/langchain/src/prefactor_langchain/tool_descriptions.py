"""Apply tool descriptions stored in Prefactor to LangChain tools."""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool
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
            args_schema = tool.get_input_schema()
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
