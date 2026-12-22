"""Tests for applying stored tool descriptions to LangChain tools."""

from __future__ import annotations

import logging
from typing import Annotated

import pytest
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, InjectedToolArg, StructuredTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from prefactor_core import ToolDescription
from prefactor_langchain import apply_tool_descriptions
from pydantic import BaseModel, Field, ValidationError, field_validator


class LookupArgs(BaseModel):
    """Args schema with a constraint and a validator."""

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
    """Tests for apply_tool_descriptions."""

    def test_applies_tool_and_parameter_descriptions(self):
        """Applies stored tool and parameter descriptions."""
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
        """Keeps the tool's validators and constraints."""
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
        """Leaves the tools passed in unchanged."""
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
        """Returns tools without stored descriptions as they are."""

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
        """Keeps the args schema when only the description is stored."""
        [patched] = apply_tool_descriptions(
            [search], {"search": ToolDescription(description="Stored search")}
        )

        assert patched is not search
        assert patched.description == "Stored search"
        assert patched.args_schema is search.args_schema

    def test_unknown_parameters_are_ignored(self):
        """Ignores stored descriptions for parameters the tool doesn't have."""
        [patched] = apply_tool_descriptions(
            [search],
            {"search": ToolDescription(parameters={"missing": "Not a parameter"})},
        )

        properties = _function(patched)["parameters"]["properties"]
        assert set(properties) == {"query"}
        assert "description" not in properties["query"]

    def test_injected_arguments_stay_hidden(self):
        """Keeps injected arguments out of the model-facing schema."""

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
        """Applies parameter descriptions to a JSON schema args schema."""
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

    def test_tool_without_an_args_schema_uses_its_inferred_schema(self):
        """Applies parameter descriptions to a tool whose schema is inferred."""

        class Weather(BaseTool):
            name: str = "weather"
            description: str = "Code weather description"

            def _run(self, city: str) -> str:
                return city

        weather = Weather()
        assert weather.args_schema is None

        [patched] = apply_tool_descriptions(
            [weather],
            {"weather": ToolDescription(parameters={"city": "Stored city"})},
        )

        properties = _function(patched)["parameters"]["properties"]
        assert properties["city"]["description"] == "Stored city"
        assert patched.invoke({"city": "Paris"}) == "Paris"
        assert weather.args_schema is None

    @pytest.mark.asyncio
    async def test_inferred_schema_leaves_out_the_runnable_config(self):
        """Keeps a config-injected tool working when its schema is inferred."""

        class Weather(BaseTool):
            name: str = "weather"
            description: str = "Code weather description"

            def _run(self, city: str, config: RunnableConfig) -> str:
                return f"{city}:{config is not None}"

        weather = Weather()
        assert weather.args_schema is None

        [patched] = apply_tool_descriptions(
            [weather],
            {"weather": ToolDescription(parameters={"city": "Stored city"})},
        )

        properties = _function(patched)["parameters"]["properties"]
        assert properties["city"]["description"] == "Stored city"
        assert "config" not in properties
        assert patched.invoke({"city": "Paris"}) == "Paris:True"
        assert await patched.ainvoke({"city": "Paris"}) == "Paris:True"

    def test_warns_when_parameter_descriptions_cannot_be_applied(self, caplog):
        """Logs a warning when a tool has no schema to describe."""

        class NoSchema(BaseTool):
            name: str = "no_schema"
            description: str = "Code description"

            def _run(self, *args, **kwargs) -> str:
                return "ok"

            def get_input_schema(self, config=None):
                return None  # type: ignore[return-value]

        with caplog.at_level(
            logging.WARNING, logger="prefactor_langchain.tool_descriptions"
        ):
            [patched] = apply_tool_descriptions(
                [NoSchema()],
                {"no_schema": ToolDescription(parameters={"value": "Stored"})},
            )

        assert patched.name == "no_schema"
        assert "no_schema" in caplog.text
