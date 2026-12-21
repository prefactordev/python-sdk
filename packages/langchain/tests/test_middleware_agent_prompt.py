"""Tests for PrefactorMiddleware.agent_prompt()."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.tools import tool
from prefactor_core import (
    AgentPromptVersionMissingError,
    PrefactorCoreClient,
    PrefactorCoreConfig,
    SchemaRegistry,
)
from prefactor_core.config import QueueConfig
from prefactor_http.config import HttpClientConfig
from prefactor_http.exceptions import PrefactorApiError, PrefactorValidationError
from prefactor_http.models.agent_prompt_version import AgentPromptVersion
from prefactor_langchain import PrefactorMiddleware


@tool
def lookup_order(order_id: str) -> str:
    """Code lookup description."""
    return order_id


PROMPT_VERSION = AgentPromptVersion.model_validate(
    {
        "id": "apv-1",
        "agent_id": "agent-1",
        "version_number": 4,
        "content_sha256": "abc",
        "content": {
            "system_prompt": "Stored system",
            "tools": [
                {
                    "name": "lookup_order",
                    "description": "Stored lookup description",
                    "parameters": [{"name": "order_id", "description": "Stored id"}],
                }
            ],
        },
    }
)


class _StubAgentInstances:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.register_calls: list[dict] = []
        self.start_calls: list[dict] = []

    async def register(self, **kwargs):
        self.register_calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result

    async def start(self, **kwargs):
        self.start_calls.append(kwargs)
        return SimpleNamespace(id=kwargs["agent_instance_id"])

    async def finish(self, **kwargs):
        return SimpleNamespace(id=kwargs["agent_instance_id"])

    async def get(self, *args, **kwargs):
        return None


class _StubAgentSpans:
    def __init__(self) -> None:
        self.create_calls: list[dict] = []

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return SimpleNamespace(id=kwargs.get("id") or "span-1")

    async def finish(self, **kwargs):
        return SimpleNamespace(id=kwargs["agent_span_id"])


class _StubHttpClient:
    def __init__(self, agent_instances: _StubAgentInstances) -> None:
        self.agent_instances = agent_instances
        self.agent_spans = _StubAgentSpans()
        self._sdk_header = ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def validate_token(self):
        return {"status": "success"}


def _config() -> PrefactorCoreConfig:
    return PrefactorCoreConfig(
        http_config=HttpClientConfig(
            api_url="https://api.test.com", api_token="token", max_retries=0
        ),
        queue_config=QueueConfig(num_workers=1, max_retries=0),
        schema_registry=SchemaRegistry(),
    )


async def _run(agent_instances: _StubAgentInstances, body):
    stub_http = _StubHttpClient(agent_instances)
    with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
        client = PrefactorCoreClient(_config())
        await client.initialize()
        middleware = PrefactorMiddleware(client=client, agent_id="agent-1")
        try:
            return await body(middleware), stub_http
        finally:
            await middleware.close()
            await client.close()


class TestMiddlewareAgentPrompt:
    @pytest.mark.asyncio
    async def test_returns_the_stored_prompt_and_reuses_the_run(self):
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )

        async def body(middleware):
            prompt = await middleware.agent_prompt(
                fallback={
                    "system_prompt": "Code system",
                    "user_message": "Code message",
                }
            )
            await middleware.abefore_agent({"messages": []}, None)
            await middleware.aafter_agent({"messages": []}, None)
            instance = await middleware.ensure_initialized()
            return prompt, instance

        (prompt, instance), stub_http = await _run(instances, body)

        assert len(instances.register_calls) == 1
        assert instance.id == "inst-1"
        assert prompt.prompt_version_id == "apv-1"
        assert prompt.version_number == 4
        assert prompt.system_prompt == "Stored system"
        assert prompt.user_message == "Code message"
        assert [c["agent_instance_id"] for c in stub_http.agent_spans.create_calls] == [
            "inst-1"
        ]

        [patched] = prompt.tools([lookup_order])
        assert patched.description == "Stored lookup description"
        schema = patched.args_schema.model_json_schema()
        assert schema["properties"]["order_id"]["description"] == "Stored id"
        assert lookup_order.description == "Code lookup description."

    @pytest.mark.asyncio
    async def test_agent_that_is_not_prompt_managed_uses_the_fallback(self):
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=None)
        )

        async def body(middleware):
            return await middleware.agent_prompt(
                fallback={"system_prompt": "Code system"}
            )

        prompt, _ = await _run(instances, body)

        assert prompt.prompt_version_id is None
        assert prompt.system_prompt == "Code system"
        assert prompt.tools([lookup_order]) == [lookup_order]

    @pytest.mark.asyncio
    async def test_missing_prompt_version_raises(self):
        instances = _StubAgentInstances(
            error=PrefactorValidationError(
                "The agent is prompt_managed but has no prompt version in this "
                "environment.",
                "agent_prompt_version_missing",
                400,
                {},
            )
        )

        async def body(middleware):
            return await middleware.agent_prompt(
                fallback={"system_prompt": "Code system"}
            )

        with pytest.raises(AgentPromptVersionMissingError):
            await _run(instances, body)

    @pytest.mark.asyncio
    async def test_other_register_failures_use_the_fallback(self, caplog):
        instances = _StubAgentInstances(
            error=PrefactorApiError("Server error", "internal_error", 503)
        )

        async def body(middleware):
            return await middleware.agent_prompt(
                fallback={"system_prompt": "Code system"}
            )

        with caplog.at_level(logging.WARNING, logger="prefactor_langchain"):
            prompt, _ = await _run(instances, body)

        assert prompt.prompt_version_id is None
        assert prompt.system_prompt == "Code system"
        assert "using the fallback" in caplog.text
        assert prompt.tools([lookup_order]) == [lookup_order]
