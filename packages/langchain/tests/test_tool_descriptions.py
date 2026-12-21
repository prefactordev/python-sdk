"""Tests for applying stored tool descriptions to LangChain tools."""

from __future__ import annotations

from typing import Annotated

import pytest
from langchain_core.tools import InjectedToolArg, StructuredTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from prefactor_core import ToolDescription
from prefactor_langchain import apply_tool_descriptions
from pydantic import BaseModel, Field, ValidationError, field_validator


class LookupArgs(BaseModel):
    order_id: Annotated[str, Field(min_length=3, description="Code order id")]
    verbose: bool = Field(default=False, description="Code verbose")

    @field_validator("order_id")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


@tool(args_schema=LookupArgs)
def lookup_order(order_id: str, verbose: bool = False) -> str:
    """Code lookup description."""
    return f"{order_id}:{verbose}"


@tool
def search(query: str) -> str:
    """Code search description."""
    return query


def _function(tool_obj) -> dict:
    return convert_to_openai_tool(tool_obj)["function"]


class TestApplyToolDescriptions:
    def test_applies_tool_and_parameter_descriptions(self):
        [patched] = apply_tool_descriptions(
            [lookup_order],
            {
                "lookup_order": ToolDescription(
                    description="Stored lookup description",
                    parameters={"order_id": "Stored order id"},
                )
            },
        )

        function = _function(patched)
        assert function["description"] == "Stored lookup description"
        properties = function["parameters"]["properties"]
        assert properties["order_id"]["description"] == "Stored order id"
        assert properties["order_id"]["minLength"] == 3
        assert properties["verbose"]["description"] == "Code verbose"
        assert properties["verbose"]["default"] is False

    def test_keeps_the_tool_validation(self):
        [patched] = apply_tool_descriptions(
            [lookup_order],
            {
                "lookup_order": ToolDescription(
                    parameters={"order_id": "Stored order id"}
                )
            },
        )

        assert patched.invoke({"order_id": "abc"}) == "ABC:False"
        with pytest.raises(ValidationError):
            patched.invoke({"order_id": "a"})

    def test_does_not_change_the_tools_passed_in(self):
        apply_tool_descriptions(
            [lookup_order],
            {
                "lookup_order": ToolDescription(
                    description="Stored", parameters={"order_id": "Stored id"}
                )
            },
        )

        function = _function(lookup_order)
        assert function["description"] == "Code lookup description."
        properties = function["parameters"]["properties"]
        assert properties["order_id"]["description"] == "Code order id"
        assert lookup_order.args_schema is LookupArgs

    def test_tools_without_stored_descriptions_are_returned_unchanged(self):
        def plain(value: str) -> str:
            return value

        result = apply_tool_descriptions(
            [lookup_order, search, plain],
            {"other_tool": ToolDescription(description="Stored")},
        )

        assert result[0] is lookup_order
        assert result[1] is search
        assert result[2] is plain

    def test_description_only_keeps_the_args_schema(self):
        [patched] = apply_tool_descriptions(
            [search], {"search": ToolDescription(description="Stored search")}
        )

        assert patched is not search
        assert patched.description == "Stored search"
        assert patched.args_schema is search.args_schema

    def test_unknown_parameters_are_ignored(self):
        [patched] = apply_tool_descriptions(
            [search],
            {"search": ToolDescription(parameters={"missing": "Not a parameter"})},
        )

        properties = _function(patched)["parameters"]["properties"]
        assert set(properties) == {"query"}
        assert "description" not in properties["query"]

    def test_injected_arguments_stay_hidden(self):
        @tool
        def lookup_user(query: str, user_id: Annotated[str, InjectedToolArg]) -> str:
            """Code description."""
            return f"{query}:{user_id}"

        [patched] = apply_tool_descriptions(
            [lookup_user],
            {"lookup_user": ToolDescription(parameters={"query": "Stored query"})},
        )

        properties = _function(patched)["parameters"]["properties"]
        assert properties == {
            "query": {"description": "Stored query", "type": "string"}
        }
        assert patched.invoke({"query": "a", "user_id": "u"}) == "a:u"

    def test_json_schema_args(self):
        json_tool = StructuredTool(
            name="json_tool",
            description="Code description",
            args_schema={
                "type": "object",
                "properties": {"city": {"type": "string", "description": "Code"}},
                "required": ["city"],
            },
            func=lambda city: city,
        )

        [patched] = apply_tool_descriptions(
            [json_tool],
            {"json_tool": ToolDescription(parameters={"city": "Stored city"})},
        )

        assert patched.args_schema["properties"]["city"]["description"] == (
            "Stored city"
        )
        assert json_tool.args_schema["properties"]["city"]["description"] == "Code"
