"""Tests for PrefactorMiddleware.agent_prompt()."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pytest
from langchain_core.tools import tool
from prefactor_core import (
    AgentInstanceHandle,
    AgentPromptLoadError,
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
    """Stand-in for the HTTP agent_instances endpoint.

    ``outcomes``, when given, are used one per register call in order: an
    exception is raised and anything else is returned.
    """

    def __init__(
        self,
        result=None,
        error: Exception | None = None,
        outcomes: list | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.outcomes = list(outcomes) if outcomes is not None else None
        self.register_calls: list[dict] = []
        self.start_calls: list[dict] = []
        self.finish_calls: list[dict] = []

    async def register(self, **kwargs):
        self.register_calls.append(kwargs)
        # Yield so that concurrent first calls can overlap here.
        await asyncio.sleep(0)
        if self.outcomes is not None:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        if self.error is not None:
            raise self.error
        return self.result

    async def start(self, **kwargs):
        self.start_calls.append(kwargs)
        return SimpleNamespace(id=kwargs["agent_instance_id"])

    async def finish(self, **kwargs):
        self.finish_calls.append(kwargs)
        return SimpleNamespace(id=kwargs["agent_instance_id"])

    async def get(self, *args, **kwargs):
        return None


class _StubAgentSpans:
    """Stand-in for the HTTP agent_spans endpoint."""

    def __init__(self) -> None:
        self.create_calls: list[dict] = []

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return SimpleNamespace(id=kwargs.get("id") or "span-1")

    async def finish(self, **kwargs):
        return SimpleNamespace(id=kwargs["agent_span_id"])


class _StubHttpClient:
    """Stand-in for PrefactorHttpClient."""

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


async def _run(
    agent_instances: _StubAgentInstances,
    body,
    execution_mode: Literal["remote", "prompt_managed"] = "prompt_managed",
):
    stub_http = _StubHttpClient(agent_instances)
    with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
        client = PrefactorCoreClient(_config())
        await client.initialize()
        middleware = PrefactorMiddleware(
            client=client, agent_id="agent-1", execution_mode=execution_mode
        )
        try:
            return await body(middleware), stub_http
        finally:
            await middleware.close()
            await client.close()


class TestMiddlewareAgentPrompt:
    """Tests for loading the stored prompt through the middleware."""

    @pytest.mark.asyncio
    async def test_returns_the_stored_prompt_and_reuses_the_run(self):
        """Returns the stored prompt and traces the agent under the same run."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )

        async def body(middleware):
            prompt = await middleware.agent_prompt()
            await middleware.abefore_agent({"messages": []}, None)
            await middleware.aafter_agent({"messages": []}, None)
            instance = await middleware.ensure_initialized()
            return prompt, instance

        (prompt, instance), stub_http = await _run(instances, body)

        assert len(instances.register_calls) == 1
        assert instance.id == "inst-1"
        assert prompt.prompt_version is PROMPT_VERSION
        assert prompt.prompt_version_id == "apv-1"
        assert prompt.version_number == 4
        assert prompt.system_prompt == "Stored system"
        assert prompt.user_message is None
        assert [c["agent_instance_id"] for c in stub_http.agent_spans.create_calls] == [
            "inst-1"
        ]

        [patched] = prompt.tools([lookup_order])
        assert patched.description == "Stored lookup description"
        schema = patched.args_schema.model_json_schema()
        assert schema["properties"]["order_id"]["description"] == "Stored id"
        assert lookup_order.description == "Code lookup description."

    @pytest.mark.asyncio
    async def test_registers_with_the_configured_execution_mode(self):
        """Sends the configured execution_mode on the agent version."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )

        async def body(middleware):
            return await middleware.agent_prompt()

        await _run(instances, body)

        [call] = instances.register_calls
        assert call["agent_version"]["execution_mode"] == "prompt_managed"

    @pytest.mark.asyncio
    async def test_registers_as_remote_by_default(self):
        """Sends execution_mode "remote" when the middleware doesn't set one."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=None)
        )
        stub_http = _StubHttpClient(instances)

        with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
            client = PrefactorCoreClient(_config())
            await client.initialize()
            middleware = PrefactorMiddleware(client=client, agent_id="agent-1")
            try:
                prompt = await middleware.agent_prompt()
            finally:
                await middleware.close()
                await client.close()

        [call] = instances.register_calls
        assert call["agent_version"]["execution_mode"] == "remote"
        assert prompt.prompt_version is None
        assert prompt.tools([lookup_order]) == [lookup_order]

    @pytest.mark.asyncio
    async def test_from_config_registers_with_the_configured_execution_mode(self):
        """from_config() sends the configured execution_mode."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )
        stub_http = _StubHttpClient(instances)

        with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
            middleware = PrefactorMiddleware.from_config(
                api_url="https://api.test.com",
                api_token="token",
                agent_id="agent-1",
                execution_mode="prompt_managed",
            )
            try:
                prompt = await middleware.agent_prompt()
            finally:
                await middleware.close()

        [call] = instances.register_calls
        assert call["agent_version"]["execution_mode"] == "prompt_managed"
        assert prompt.prompt_version is PROMPT_VERSION

    @pytest.mark.asyncio
    async def test_agent_that_is_not_prompt_managed_has_no_stored_prompt(self):
        """Returns no stored values and unchanged tools when not prompt_managed."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=None)
        )

        async def body(middleware):
            return await middleware.agent_prompt()

        prompt, _ = await _run(instances, body, execution_mode="remote")

        assert prompt.prompt_version is None
        assert prompt.system_prompt is None
        assert prompt.user_message is None
        assert prompt.tools([lookup_order]) == [lookup_order]

    @pytest.mark.asyncio
    async def test_missing_prompt_version_raises(self):
        """Raises AgentPromptVersionMissingError for a missing prompt version."""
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
            return await middleware.agent_prompt()

        with pytest.raises(AgentPromptVersionMissingError) as raised:
            await _run(instances, body)

        assert isinstance(raised.value, AgentPromptLoadError)
        assert raised.value.cause is instances.error

    @pytest.mark.asyncio
    async def test_other_register_failures_raise_a_load_error(self):
        """Raises AgentPromptLoadError for any other register failure."""
        error = PrefactorApiError("Server error", "internal_error", 503)
        instances = _StubAgentInstances(error=error)

        async def body(middleware):
            with pytest.raises(AgentPromptLoadError) as raised:
                await middleware.agent_prompt()
            return raised.value, middleware._instance

        (raised, instance), _ = await _run(instances, body)

        assert not isinstance(raised, AgentPromptVersionMissingError)
        assert raised.cause is error
        assert raised.__cause__ is error
        assert str(raised) == (
            "Could not load the agent prompt from Prefactor: Server error"
        )
        assert instance is None

    @pytest.mark.asyncio
    async def test_network_failures_raise_a_load_error(self):
        """Raises AgentPromptLoadError when Prefactor can't be reached."""
        error = ConnectionError("Prefactor is unreachable")
        instances = _StubAgentInstances(error=error)

        async def body(middleware):
            return await middleware.agent_prompt()

        with pytest.raises(AgentPromptLoadError) as raised:
            await _run(instances, body)

        assert raised.value.cause is error

    @pytest.mark.asyncio
    async def test_failed_start_does_not_keep_the_run(self):
        """Doesn't keep a run that failed to start for a later call to reuse."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )

        async def body(middleware):
            with (
                patch.object(
                    AgentInstanceHandle,
                    "start",
                    side_effect=RuntimeError("queue closed"),
                ),
                pytest.raises(AgentPromptLoadError),
            ):
                await middleware.agent_prompt()
            return middleware._instance

        instance, _ = await _run(instances, body)

        assert instance is None

    @pytest.mark.asyncio
    async def test_failed_start_finishes_the_registered_run(self):
        """Finishes a run that registered but failed to start."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )
        error = RuntimeError("start failed")

        async def body(middleware):
            with (
                patch.object(AgentInstanceHandle, "start", side_effect=error),
                pytest.raises(AgentPromptLoadError) as raised,
            ):
                await middleware.agent_prompt()
            return raised.value, middleware._client._current_instance_id

        (raised, current_instance_id), _ = await _run(instances, body)

        assert raised.cause is error
        assert current_instance_id is None
        assert [
            (c["agent_instance_id"], c["status"]) for c in instances.finish_calls
        ] == [("inst-1", "failed")]

    @pytest.mark.asyncio
    async def test_failed_finish_after_a_failed_start_keeps_the_start_error(self):
        """Raises the start error when finishing the failed run also fails."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )
        error = RuntimeError("start failed")

        async def body(middleware):
            with (
                patch.object(AgentInstanceHandle, "start", side_effect=error),
                patch.object(
                    AgentInstanceHandle,
                    "finish",
                    side_effect=RuntimeError("finish failed"),
                ),
                pytest.raises(AgentPromptLoadError) as raised,
            ):
                await middleware.agent_prompt()
            return raised.value

        raised, _ = await _run(instances, body)

        assert raised.cause is error

    @pytest.mark.asyncio
    async def test_close_ends_the_run_and_the_next_call_registers_another(self):
        """After close(), agent_prompt() registers a new run on the same client."""
        instances = _StubAgentInstances(
            outcomes=[
                SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION),
                SimpleNamespace(id="inst-2", agent_prompt_version=PROMPT_VERSION),
            ]
        )

        async def body(middleware):
            await middleware.agent_prompt()
            first = await middleware.ensure_initialized()
            await middleware.close()
            prompt = await middleware.agent_prompt()
            second = await middleware.ensure_initialized()
            return first, second, prompt

        (first, second, prompt), _ = await _run(instances, body)

        assert len(instances.register_calls) == 2
        assert (first.id, second.id) == ("inst-1", "inst-2")
        assert prompt.prompt_version is PROMPT_VERSION
        assert [
            (c["agent_instance_id"], c["status"]) for c in instances.finish_calls
        ] == [("inst-1", "complete"), ("inst-2", "complete")]

    @pytest.mark.asyncio
    async def test_given_instance_keeps_its_prompt_after_close(self):
        """With a given instance, close() leaves it alone and keeps its prompt."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )
        stub_http = _StubHttpClient(instances)

        with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
            client = PrefactorCoreClient(_config())
            await client.initialize()
            try:
                instance = await client.create_agent_instance(
                    agent_id="agent-1",
                    agent_version={"name": "v1"},
                    agent_schema_version={"span_schemas": {}},
                    execution_mode="prompt_managed",
                )
                middleware = PrefactorMiddleware(instance=instance)

                first = await middleware.agent_prompt()
                await middleware.close()
                second = await middleware.agent_prompt()
            finally:
                await client.close()

        assert first.prompt_version is PROMPT_VERSION
        assert second.prompt_version is PROMPT_VERSION
        assert len(instances.register_calls) == 1
        assert instances.finish_calls == []

    @pytest.mark.asyncio
    async def test_from_config_registers_another_run_after_close(self):
        """A middleware from from_config() opens a new client after close()."""
        instances = _StubAgentInstances(
            outcomes=[
                SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION),
                SimpleNamespace(id="inst-2", agent_prompt_version=PROMPT_VERSION),
            ]
        )
        stub_http = _StubHttpClient(instances)

        with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
            middleware = PrefactorMiddleware.from_config(
                api_url="https://api.test.com",
                api_token="token",
                agent_id="agent-1",
                execution_mode="prompt_managed",
            )
            await middleware.agent_prompt()
            await middleware.close()

            prompt = await middleware.agent_prompt()
            second = await middleware.ensure_initialized()
            await middleware.close()

        assert prompt.prompt_version is PROMPT_VERSION
        assert second.id == "inst-2"
        assert len(instances.register_calls) == 2
        assert [
            (c["agent_instance_id"], c["status"]) for c in instances.finish_calls
        ] == [("inst-1", "complete"), ("inst-2", "complete")]


class TestMiddlewareConcurrentFirstCalls:
    """Tests for first calls that run at the same time."""

    @pytest.mark.asyncio
    async def test_concurrent_first_calls_register_one_run(self):
        """Two first calls at the same time register only one run."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION)
        )

        async def body(middleware):
            prompt, instance = await asyncio.gather(
                middleware.agent_prompt(), middleware.ensure_initialized()
            )
            return prompt, instance

        (prompt, instance), _ = await _run(instances, body)

        assert len(instances.register_calls) == 1
        assert len(instances.start_calls) == 1
        assert instance.id == "inst-1"
        assert prompt.prompt_version is PROMPT_VERSION


def _missing_prompt_version_error() -> PrefactorValidationError:
    return PrefactorValidationError(
        "The agent is prompt_managed but has no prompt version in this environment.",
        "agent_prompt_version_missing",
        400,
        {},
    )


class TestMiddlewareRunAfterAFailedAgentPrompt:
    """Tests for running the agent anyway after agent_prompt() raised."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            _missing_prompt_version_error(),
            PrefactorApiError("Server error", "internal_error", 503),
        ],
        ids=["prompt_version_missing", "server_error"],
    )
    async def test_the_run_is_not_recorded_and_calls_still_work(self, error, caplog):
        """Model and tool calls work, and nothing registers or records the run."""
        instances = _StubAgentInstances(error=error)

        async def model_handler(request):
            return "model result"

        async def tool_handler(request):
            return "tool result"

        async def body(middleware):
            with pytest.raises(AgentPromptLoadError):
                await middleware.agent_prompt()
            # The service has recovered, but this run must not be recorded
            # against a prompt it didn't use.
            instances.error = None
            instances.result = SimpleNamespace(
                id="inst-1", agent_prompt_version=PROMPT_VERSION
            )
            with caplog.at_level("WARNING", logger="prefactor_langchain.middleware"):
                before = await middleware.abefore_agent({"messages": []}, None)
                model = await middleware.awrap_model_call(
                    SimpleNamespace(messages=[]), model_handler
                )
                tool = await middleware.awrap_tool_call(
                    SimpleNamespace(tool_call={"name": "lookup_order", "args": {}}),
                    tool_handler,
                )
                sync_model = middleware.wrap_model_call(
                    SimpleNamespace(messages=[]), lambda request: "sync result"
                )
                after = await middleware.aafter_agent({"messages": []}, None)
            return before, model, tool, sync_model, after

        (before, model, tool, sync_model, after), stub_http = await _run(
            instances, body
        )

        assert (before, model, tool, sync_model, after) == (
            None,
            "model result",
            "tool result",
            "sync result",
            None,
        )
        assert len(instances.register_calls) == 1
        assert stub_http.agent_spans.create_calls == []
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "won't be recorded" in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_a_later_agent_prompt_call_tries_again(self):
        """The next agent_prompt() registers again, and the hooks trace that run."""
        instances = _StubAgentInstances(
            outcomes=[
                _missing_prompt_version_error(),
                SimpleNamespace(id="inst-1", agent_prompt_version=PROMPT_VERSION),
            ]
        )

        async def body(middleware):
            with pytest.raises(AgentPromptVersionMissingError):
                await middleware.agent_prompt()
            prompt = await middleware.agent_prompt()
            await middleware.abefore_agent({"messages": []}, None)
            await middleware.aafter_agent({"messages": []}, None)
            return prompt

        prompt, stub_http = await _run(instances, body)

        assert prompt.prompt_version is PROMPT_VERSION
        assert len(instances.register_calls) == 2
        assert [c["agent_instance_id"] for c in stub_http.agent_spans.create_calls] == [
            "inst-1"
        ]

    @pytest.mark.asyncio
    async def test_close_clears_the_failure_for_the_next_run(self):
        """After close(), the next run registers and is recorded again."""
        instances = _StubAgentInstances(
            outcomes=[
                _missing_prompt_version_error(),
                SimpleNamespace(id="inst-1", agent_prompt_version=None),
            ]
        )

        async def body(middleware):
            with pytest.raises(AgentPromptLoadError):
                await middleware.agent_prompt()
            await middleware.close()
            await middleware.abefore_agent({"messages": []}, None)
            await middleware.aafter_agent({"messages": []}, None)

        _, stub_http = await _run(instances, body)

        assert len(instances.register_calls) == 2
        assert [c["agent_instance_id"] for c in stub_http.agent_spans.create_calls] == [
            "inst-1"
        ]
