"""Tests for AgentInstance and AgentSpan endpoint clients."""

import pytest
from aioresponses import aioresponses
from prefactor_http import (
    HttpClientConfig,
    PrefactorHttpClient,
    PrefactorResponseContractError,
    PrefactorValidationError,
    RegisteredAgentInstance,
)
from yarl import URL

NOW = "2024-01-01T00:00:00Z"

MOCK_INSTANCE = {
    "type": "agent_instance",
    "id": "inst-1",
    "account_id": "acct-1",
    "agent_id": "agent-1",
    "agent_version_id": "ver-1",
    "environment_id": "env-1",
    "agent_deployment_id": "depl-1",
    "status": "active",
    "inserted_at": NOW,
    "updated_at": NOW,
    "started_at": NOW,
    "finished_at": None,
}

MOCK_SPAN = {
    "type": "agent_span",
    "id": "span-1",
    "account_id": "acct-1",
    "agent_id": "agent-1",
    "agent_instance_id": "inst-1",
    "parent_span_id": None,
    "schema_name": "tool_call",
    "schema_title": "Tool Call",
    "status": "active",
    "payload": {"tool": "search"},
    "result_payload": None,
    "summary": None,
    "started_at": NOW,
    "inserted_at": NOW,
    "updated_at": NOW,
    "finished_at": None,
}


def get_request_body(mock, method, url):
    """Extract JSON body from the first matching aioresponses request."""
    key = (method, URL(url))
    call = mock.requests[key][0]
    return call.kwargs["json"]


@pytest.fixture
def config():
    return HttpClientConfig(
        api_url="https://api.test.com",
        api_token="test-token",
        max_retries=0,
    )


class TestAgentInstanceEndpoints:
    """Tests for AgentInstanceClient endpoints."""

    REGISTER_URL = "https://api.test.com/api/v1/agent_instance/register"

    async def _register(self, config, response: dict, status: int = 200):
        with aioresponses() as m:
            m.post(self.REGISTER_URL, payload=response, status=status)
            async with PrefactorHttpClient(config) as client:
                return await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={},
                    agent_schema_version={},
                )

    @pytest.mark.asyncio
    async def test_register_parses_the_agent_prompt_version(self, config):
        """register() returns the prompt version of a prompt_managed agent."""
        result = await self._register(
            config,
            {
                "status": "success",
                "details": {**MOCK_INSTANCE, "agent_prompt_version_id": "apv-1"},
                "agent_prompt_version": {
                    "type": "agent_prompt_version",
                    "id": "apv-1",
                    "account_id": "acct-1",
                    "agent_id": "agent-1",
                    "version_number": 2,
                    "content_sha256": "abc",
                    "created_by_admin_user_id": None,
                    "created_by_api_token_id": "tok-1",
                    "inserted_at": NOW,
                    "content": {
                        "system_prompt": "You are a support agent.",
                        "tools": [
                            {
                                "name": "lookup_order",
                                "description": "Looks up an order by id.",
                                "parameters": [
                                    {"name": "order_id", "description": "Order id"},
                                    {"name": "verbose"},
                                ],
                            },
                            {"name": "search"},
                        ],
                    },
                },
            },
        )

        assert isinstance(result, RegisteredAgentInstance)
        assert result.id == "inst-1"
        assert result.agent_prompt_version_id == "apv-1"
        version = result.agent_prompt_version
        assert version is not None
        assert version.id == "apv-1"
        assert version.version_number == 2
        assert version.content.system_prompt == "You are a support agent."
        assert version.content.user_message is None
        lookup, search = version.content.tools
        assert lookup.description == "Looks up an order by id."
        assert [(p.name, p.description) for p in lookup.parameters] == [
            ("order_id", "Order id"),
            ("verbose", None),
        ]
        assert search.description is None
        assert search.parameters == []

    @pytest.mark.asyncio
    async def test_register_null_agent_prompt_version(self, config):
        """register() returns no prompt version for other agents."""
        result = await self._register(
            config,
            {
                "status": "success",
                "details": MOCK_INSTANCE,
                "agent_prompt_version": None,
            },
        )

        assert result.agent_prompt_version is None
        assert result.agent_prompt_version_id is None

    @pytest.mark.asyncio
    async def test_register_without_agent_prompt_version_field(self, config):
        """register() accepts responses from servers without prompt versions."""
        result = await self._register(
            config, {"status": "success", "details": MOCK_INSTANCE}
        )

        assert result.agent_prompt_version is None

    @pytest.mark.asyncio
    async def test_register_unreadable_agent_prompt_version(self, config):
        """register() rejects a prompt version it can't read."""
        with pytest.raises(PrefactorResponseContractError):
            await self._register(
                config,
                {
                    "status": "success",
                    "details": MOCK_INSTANCE,
                    "agent_prompt_version": {"id": "apv-1", "content": "text"},
                },
            )

    @pytest.mark.asyncio
    async def test_register_missing_prompt_version_error(self, config):
        """register() raises the API error when there is no prompt version."""
        message = (
            "The agent is prompt_managed but has no prompt version in this environment."
        )
        with pytest.raises(PrefactorValidationError) as raised:
            await self._register(
                config,
                {
                    "status": "error",
                    "code": "agent_prompt_version_missing",
                    "message": message,
                },
                status=400,
            )

        assert raised.value.code == "agent_prompt_version_missing"
        assert str(raised.value) == message

    @pytest.mark.asyncio
    async def test_register_with_update_current_version(self, config):
        """register() sends update_current_version in payload."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={"name": "v1"},
                    agent_schema_version={"span_schemas": {}},
                    update_current_version=False,
                )

            assert result.id == "inst-1"
            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_instance/register"
            )
            assert body["update_current_version"] is False

    @pytest.mark.asyncio
    async def test_register_default_update_current_version(self, config):
        """register() defaults update_current_version to True."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )

            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={},
                    agent_schema_version={},
                )

            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_instance/register"
            )
            assert body["update_current_version"] is True

    @pytest.mark.asyncio
    async def test_register_with_environment_id(self, config):
        """register() sends environment_id in payload when provided."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={},
                    agent_schema_version={},
                    environment_id="env-1",
                )
        body = get_request_body(
            m, "POST", "https://api.test.com/api/v1/agent_instance/register"
        )
        assert body["environment_id"] == "env-1"

    @pytest.mark.asyncio
    async def test_register_without_environment_id_omits_field(self, config):
        """register() omits environment_id from payload when not provided."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={},
                    agent_schema_version={},
                )
        body = get_request_body(
            m, "POST", "https://api.test.com/api/v1/agent_instance/register"
        )
        assert "environment_id" not in body

    @pytest.mark.asyncio
    async def test_register_without_agent_id_omits_field(self, config):
        """register() omits agent_id from payload when not provided."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.register(
                    agent_version={},
                    agent_schema_version={},
                )
        body = get_request_body(
            m, "POST", "https://api.test.com/api/v1/agent_instance/register"
        )
        assert "agent_id" not in body

    @pytest.mark.asyncio
    async def test_register_with_environment_id_only(self, config):
        """register() can send environment_id without agent_id."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.register(
                    agent_version={},
                    agent_schema_version={},
                    environment_id="env-1",
                )
        body = get_request_body(
            m, "POST", "https://api.test.com/api/v1/agent_instance/register"
        )
        assert body["environment_id"] == "env-1"
        assert "agent_id" not in body

    @pytest.mark.asyncio
    async def test_register_with_agent_id_only(self, config):
        """register() can send agent_id without environment_id."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={},
                    agent_schema_version={},
                )
        body = get_request_body(
            m, "POST", "https://api.test.com/api/v1/agent_instance/register"
        )
        assert body["agent_id"] == "agent-1"
        assert "environment_id" not in body

    @pytest.mark.asyncio
    async def test_finish_with_status(self, config):
        """finish() sends status in payload."""
        finished_instance = {**MOCK_INSTANCE, "status": "failed", "finished_at": NOW}
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/inst-1/finish",
                payload={"status": "success", "details": finished_instance},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_instances.finish("inst-1", status="failed")

            assert result.status == "failed"
            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_instance/inst-1/finish"
            )
            assert body["status"] == "failed"

    @pytest.mark.asyncio
    async def test_finish_without_status(self, config):
        """finish() omits status from payload when not provided."""
        finished_instance = {**MOCK_INSTANCE, "status": "complete", "finished_at": NOW}
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/inst-1/finish",
                payload={"status": "success", "details": finished_instance},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_instances.finish("inst-1")

            assert result.status == "complete"
            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_instance/inst-1/finish"
            )
            assert "status" not in body

    @pytest.mark.asyncio
    async def test_register_invalid_response_shape_raises_contract_error(self, config):
        """register() should wrap response model validation failures."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/register",
                payload={"status": "success", "details": {"id": "inst-1"}},
            )

            async with PrefactorHttpClient(config) as client:
                with pytest.raises(PrefactorResponseContractError):
                    await client.agent_instances.register(
                        agent_id="agent-1",
                        agent_version={"name": "v1"},
                        agent_schema_version={"span_schemas": {}},
                    )

    @pytest.mark.asyncio
    async def test_record_quality_sends_name_and_payload(self, config):
        """record_quality() sends name and payload to the record_quality endpoint."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                result = await client.agent_instances.record_quality(
                    agent_instance_id="inst-1",
                    name="summary_quality",
                    payload={"score": 0.95},
                )
        body = get_request_body(
            m,
            "POST",
            "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
        )
        assert body["name"] == "summary_quality"
        assert body["payload"] == {"score": 0.95}
        assert result.id == "inst-1"

    @pytest.mark.asyncio
    async def test_record_quality_with_null_payload(self, config):
        """record_quality() sends null payload to remove a quality entry."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.record_quality(
                    agent_instance_id="inst-1",
                    name="summary_quality",
                    payload=None,
                )
        body = get_request_body(
            m,
            "POST",
            "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
        )
        assert body["name"] == "summary_quality"
        assert body["payload"] is None

    @pytest.mark.asyncio
    async def test_record_quality_with_idempotency_key(self, config):
        """record_quality() sends idempotency_key when provided."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
                payload={"status": "success", "details": MOCK_INSTANCE},
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_instances.record_quality(
                    agent_instance_id="inst-1",
                    name="summary_quality",
                    payload={"score": 0.9},
                    idempotency_key="key-123",
                )
        body = get_request_body(
            m,
            "POST",
            "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
        )
        assert body["idempotency_key"] == "key-123"

    @pytest.mark.asyncio
    async def test_record_quality_invalid_response_raises_contract_error(self, config):
        """record_quality() should wrap response model validation failures."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_instance/inst-1/record_quality",
                payload={"status": "success", "details": {"id": "inst-1"}},
            )
            async with PrefactorHttpClient(config) as client:
                with pytest.raises(PrefactorResponseContractError):
                    await client.agent_instances.record_quality(
                        agent_instance_id="inst-1",
                        name="summary_quality",
                        payload={"score": 0.9},
                    )


class TestAgentSpanEndpoints:
    """Tests for AgentSpanClient endpoints."""

    @pytest.mark.asyncio
    async def test_create_with_status(self, config):
        """create() sends status in payload wrapped in details."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans",
                payload={"status": "success", "details": MOCK_SPAN},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="tool_call",
                    status="active",
                )

            assert result.id == "span-1"
            assert result.status == "active"
            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_spans"
            )
            assert body["details"]["status"] == "active"

    @pytest.mark.asyncio
    async def test_create_with_result_payload(self, config):
        """create() sends result_payload in payload wrapped in details."""
        span_with_result = {**MOCK_SPAN, "result_payload": {"output": "hello"}}
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans",
                payload={"status": "success", "details": span_with_result},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="tool_call",
                    status="complete",
                    result_payload={"output": "hello"},
                )

            assert result.result_payload == {"output": "hello"}
            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_spans"
            )
            assert body["details"]["result_payload"] == {"output": "hello"}

    @pytest.mark.asyncio
    async def test_finish_with_status(self, config):
        """finish() sends status in payload."""
        finished_span = {**MOCK_SPAN, "status": "failed", "finished_at": NOW}
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans/span-1/finish",
                payload={"status": "success", "details": finished_span},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_spans.finish("span-1", status="failed")

            assert result.status == "failed"
            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_spans/span-1/finish"
            )
            assert body["status"] == "failed"

    @pytest.mark.asyncio
    async def test_finish_with_result_payload(self, config):
        """finish() sends result_payload in payload."""
        finished_span = {
            **MOCK_SPAN,
            "status": "complete",
            "finished_at": NOW,
            "result_payload": {"result": 42},
        }
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans/span-1/finish",
                payload={"status": "success", "details": finished_span},
            )

            async with PrefactorHttpClient(config) as client:
                result = await client.agent_spans.finish(
                    "span-1",
                    status="complete",
                    result_payload={"result": 42},
                )

            assert result.result_payload == {"result": 42}

    @pytest.mark.asyncio
    async def test_finish_without_status(self, config):
        """finish() omits status from payload when not provided."""
        finished_span = {**MOCK_SPAN, "status": "complete", "finished_at": NOW}
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans/span-1/finish",
                payload={"status": "success", "details": finished_span},
            )

            async with PrefactorHttpClient(config) as client:
                await client.agent_spans.finish("span-1")

            body = get_request_body(
                m, "POST", "https://api.test.com/api/v1/agent_spans/span-1/finish"
            )
            assert "status" not in body
            assert "result_payload" not in body


class TestIdempotencyKeyValidation:
    """Tests that oversized idempotency keys are rejected before making HTTP calls."""

    @pytest.mark.asyncio
    async def test_agent_span_create_rejects_oversized_key(self, config):
        async with PrefactorHttpClient(config) as client:
            with pytest.raises(ValueError, match="64 characters"):
                await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="tool_call",
                    status="active",
                    idempotency_key="a" * 65,
                )

    @pytest.mark.asyncio
    async def test_agent_span_finish_rejects_oversized_key(self, config):
        async with PrefactorHttpClient(config) as client:
            with pytest.raises(ValueError, match="64 characters"):
                await client.agent_spans.finish(
                    "span-1",
                    idempotency_key="a" * 65,
                )

    @pytest.mark.asyncio
    async def test_agent_instance_register_rejects_oversized_key(self, config):
        async with PrefactorHttpClient(config) as client:
            with pytest.raises(ValueError, match="64 characters"):
                await client.agent_instances.register(
                    agent_id="agent-1",
                    agent_version={},
                    agent_schema_version={},
                    idempotency_key="a" * 65,
                )

    @pytest.mark.asyncio
    async def test_agent_instance_start_rejects_oversized_key(self, config):
        async with PrefactorHttpClient(config) as client:
            with pytest.raises(ValueError, match="64 characters"):
                await client.agent_instances.start(
                    "inst-1",
                    idempotency_key="a" * 65,
                )

    @pytest.mark.asyncio
    async def test_agent_instance_finish_rejects_oversized_key(self, config):
        async with PrefactorHttpClient(config) as client:
            with pytest.raises(ValueError, match="64 characters"):
                await client.agent_instances.finish(
                    "inst-1",
                    idempotency_key="a" * 65,
                )

    @pytest.mark.asyncio
    async def test_exactly_64_chars_is_accepted(self, config):
        """A key of exactly 64 characters should not raise."""
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans",
                payload={"status": "success", "details": MOCK_SPAN},
            )
            async with PrefactorHttpClient(config) as client:
                result = await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="tool_call",
                    status="active",
                    idempotency_key="a" * 64,
                )
            assert result.id == "span-1"


class TestAgentInstanceGet:
    async def test_get_returns_agent_instance(self, config):
        instance_data = {
            "status": "success",
            "details": {
                "type": "agent_instance",
                "id": "inst-123",
                "account_id": "acc-1",
                "agent_id": "agent-1",
                "agent_version_id": "ver-1",
                "environment_id": "env-1",
                "agent_deployment_id": "dep-1",
                "status": "terminated",
                "termination_reason": "admin terminated",
                "inserted_at": NOW,
                "updated_at": NOW,
            },
        }

        with aioresponses() as m:
            m.get(
                "https://api.test.com/api/v1/agent_instance/inst-123",
                payload=instance_data,
            )
            async with PrefactorHttpClient(config) as client:
                result = await client.agent_instances.get("inst-123")

        assert result.id == "inst-123"
        assert result.status == "terminated"
        assert result.termination_reason == "admin terminated"


class TestAgentSpanControlSignal:
    async def test_create_calls_callback_when_control_signal_present(self, config):
        from unittest.mock import MagicMock

        span_data = {
            "status": "success",
            "details": {**MOCK_SPAN},
            "control": {"terminate": True, "reason": "demo termination"},
        }

        callback = MagicMock()
        with aioresponses() as m:
            m.post("https://api.test.com/api/v1/agent_spans", payload=span_data)
            async with PrefactorHttpClient(config) as client:
                await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="langchain:llm",
                    status="pending",
                    control_signal_callback=callback,
                )

        callback.assert_called_once_with("demo termination")

    async def test_create_no_callback_when_control_absent(self, config):
        from unittest.mock import MagicMock

        span_data = {"status": "success", "details": {**MOCK_SPAN}}

        callback = MagicMock()
        with aioresponses() as m:
            m.post("https://api.test.com/api/v1/agent_spans", payload=span_data)
            async with PrefactorHttpClient(config) as client:
                await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="langchain:llm",
                    status="pending",
                    control_signal_callback=callback,
                )

        callback.assert_not_called()

    async def test_create_ignores_non_dict_control_payload(self, config):
        from unittest.mock import MagicMock

        span_data = {
            "status": "success",
            "details": {**MOCK_SPAN},
            "control": "terminate",
        }

        callback = MagicMock()
        with aioresponses() as m:
            m.post("https://api.test.com/api/v1/agent_spans", payload=span_data)
            async with PrefactorHttpClient(config) as client:
                await client.agent_spans.create(
                    agent_instance_id="inst-1",
                    schema_name="langchain:llm",
                    status="pending",
                    control_signal_callback=callback,
                )

        callback.assert_not_called()

    async def test_finish_calls_callback_when_control_signal_present(self, config):
        from unittest.mock import MagicMock

        span_data = {
            "status": "success",
            "details": {**MOCK_SPAN},
            "control": {"terminate": True, "reason": None},
        }

        callback = MagicMock()
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans/span-1/finish",
                payload=span_data,
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_spans.finish(
                    agent_span_id="span-1",
                    control_signal_callback=callback,
                )

        callback.assert_called_once_with(None)

    async def test_finish_ignores_non_dict_control_payload(self, config):
        from unittest.mock import MagicMock

        span_data = {
            "status": "success",
            "details": {**MOCK_SPAN},
            "control": ["terminate"],
        }

        callback = MagicMock()
        with aioresponses() as m:
            m.post(
                "https://api.test.com/api/v1/agent_spans/span-1/finish",
                payload=span_data,
            )
            async with PrefactorHttpClient(config) as client:
                await client.agent_spans.finish(
                    agent_span_id="span-1",
                    control_signal_callback=callback,
                )

        callback.assert_not_called()
