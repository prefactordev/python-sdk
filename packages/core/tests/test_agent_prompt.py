"""Tests for running an agent with its stored prompt version."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from prefactor_core import (
    AgentPrompt,
    AgentPromptLoadError,
    AgentPromptVersionMissingError,
    PrefactorCoreClient,
    ToolDescription,
)
from prefactor_core.config import PrefactorCoreConfig, QueueConfig
from prefactor_core.prompt import prompt_version_missing_error
from prefactor_http.config import HttpClientConfig
from prefactor_http.exceptions import (
    PrefactorApiError,
    PrefactorResponseContractError,
    PrefactorValidationError,
)
from prefactor_http.models.agent_prompt_version import AgentPromptVersion
from pydantic import ValidationError

MISSING_MESSAGE = (
    "The agent is prompt_managed but has no prompt version in this environment. "
    "Set one with agent_prompt_versions/create or "
    "agent_deployments/set_prompt_version."
)


def _prompt_version(content: dict) -> AgentPromptVersion:
    return AgentPromptVersion.model_validate(
        {
            "type": "agent_prompt_version",
            "id": "apv-1",
            "agent_id": "agent-1",
            "version_number": 3,
            "content_sha256": "abc",
            "content": content,
        }
    )


def _make_config() -> PrefactorCoreConfig:
    return PrefactorCoreConfig(
        http_config=HttpClientConfig(
            api_url="https://api.test.com",
            api_token="test-token",
            max_retries=0,
        ),
        queue_config=QueueConfig(num_workers=1, max_retries=0),
    )


class _StubAgentInstances:
    """Stand-in for the HTTP agent_instances endpoint."""

    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.register_calls: list[dict] = []

    async def register(self, **kwargs):
        self.register_calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result

    async def start(self, **kwargs):
        return SimpleNamespace(id=kwargs["agent_instance_id"])

    async def finish(self, **kwargs):
        return SimpleNamespace(id=kwargs["agent_instance_id"])


class _StubHttpClient:
    """Stand-in for PrefactorHttpClient."""

    def __init__(self, agent_instances: _StubAgentInstances) -> None:
        self.agent_instances = agent_instances

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def validate_token(self):
        return {"status": "success"}


async def _create_instance(agent_instances: _StubAgentInstances):
    stub_http = _StubHttpClient(agent_instances)
    with patch("prefactor_core.client.PrefactorHttpClient", return_value=stub_http):
        async with PrefactorCoreClient(_make_config()) as client:
            return await client.create_agent_instance(
                agent_id="agent-1",
                agent_version={"name": "v1"},
                agent_schema_version={"span_schemas": {}},
            )


class TestAgentPrompt:
    """Tests for AgentPrompt built from a stored prompt version."""

    def test_exposes_the_stored_values(self):
        """Exposes the prompt version, prompts and tool descriptions as stored."""
        version = _prompt_version(
            {
                "system_prompt": "Stored system",
                "user_message": "Stored message",
                "tools": [
                    {
                        "name": "lookup_order",
                        "description": "Stored tool",
                        "parameters": [
                            {"name": "order_id", "description": "Stored id"},
                            {"name": "verbose"},
                        ],
                    }
                ],
            }
        )

        prompt = AgentPrompt.from_prompt_version(version)

        assert prompt.prompt_version is version
        assert prompt.prompt_version_id == "apv-1"
        assert prompt.version_number == 3
        assert prompt.system_prompt == "Stored system"
        assert prompt.user_message == "Stored message"
        assert prompt.tool_descriptions == {
            "lookup_order": ToolDescription(
                description="Stored tool", parameters={"order_id": "Stored id"}
            )
        }

    def test_values_the_prompt_version_does_not_have_are_none(self):
        """Leaves prompts the prompt version doesn't have as None."""
        version = _prompt_version({"system_prompt": "Stored system"})

        prompt = AgentPrompt.from_prompt_version(version)

        assert prompt.system_prompt == "Stored system"
        assert prompt.user_message is None
        assert prompt.tool_descriptions == {}

    def test_without_a_prompt_version_everything_is_none(self):
        """Has no stored values when the agent is not prompt_managed."""
        prompt = AgentPrompt.from_prompt_version(None)

        assert prompt.prompt_version is None
        assert prompt.prompt_version_id is None
        assert prompt.version_number is None
        assert prompt.system_prompt is None
        assert prompt.user_message is None
        assert prompt.tool_descriptions == {}

    def test_tools_uses_the_integration_applier(self):
        """Passes the stored tool descriptions to the integration's applier."""
        version = _prompt_version(
            {"tools": [{"name": "search", "description": "Stored"}]}
        )
        calls = []

        def applier(tools, descriptions):
            calls.append(descriptions)
            return ["applied"]

        prompt = AgentPrompt.from_prompt_version(version, tool_applier=applier)

        assert prompt.tools(["tool"]) == ["applied"]
        assert calls == [{"search": ToolDescription(description="Stored")}]

    def test_tools_without_an_applier_raises(self):
        """Raises when the integration doesn't support stored tool descriptions."""
        prompt = AgentPrompt.from_prompt_version(_prompt_version({}))

        with pytest.raises(NotImplementedError):
            prompt.tools([])

    def test_tools_without_a_prompt_version_returns_the_tools_unchanged(self):
        """Returns the tools as they are when the agent is not prompt_managed."""
        tools = ["tool"]
        prompt = AgentPrompt.from_prompt_version(None)

        assert prompt.tools(tools) is tools

    def test_there_is_no_fallback(self):
        """Doesn't take prompts from code; callers supply their own fallback."""
        fallback = {"system_prompt": "Code system"}

        with pytest.raises(TypeError):
            AgentPrompt.from_prompt_version(None, fallback=fallback)  # ty: ignore[unknown-argument]


class TestAgentPromptLoadError:
    """Tests for the errors raised when the prompt can't be loaded."""

    def test_keeps_the_cause(self):
        """Keeps the underlying error as its cause."""
        cause = ConnectionError("unreachable")

        error = AgentPromptLoadError("Could not load", cause=cause)

        assert error.cause is cause
        assert str(error) == "Could not load"

    def test_missing_prompt_version_is_a_load_error(self):
        """Lets one except clause catch a missing prompt version too."""
        cause = PrefactorValidationError(
            MISSING_MESSAGE, "agent_prompt_version_missing", 400, {}
        )

        error = AgentPromptVersionMissingError("Missing", cause=cause)

        assert isinstance(error, AgentPromptLoadError)
        assert error.cause is cause


class TestPromptVersionMissingError:
    """Tests for recognising the missing prompt version error."""

    def test_recognises_the_missing_prompt_version_error(self):
        """Recognises the agent_prompt_version_missing error."""
        error = PrefactorValidationError(
            MISSING_MESSAGE, "agent_prompt_version_missing", 400, {}
        )

        missing = prompt_version_missing_error(error)

        assert isinstance(missing, AgentPromptVersionMissingError)
        assert missing.cause is error
        assert MISSING_MESSAGE in str(missing)

    def test_recognises_the_code_whatever_the_message(self):
        """Recognises the error by its code, not its message."""
        error = PrefactorValidationError(
            "Some new wording", "agent_prompt_version_missing", 400, {}
        )

        missing = prompt_version_missing_error(error)

        assert isinstance(missing, AgentPromptVersionMissingError)
        assert "Some new wording" in str(missing)

    def test_ignores_invalid_value_with_the_missing_prompt_version_message(self):
        """Ignores another code even with the same message."""
        error = PrefactorValidationError(MISSING_MESSAGE, "invalid_value", 400, {})

        assert prompt_version_missing_error(error) is None

    def test_ignores_other_invalid_value_errors(self):
        """Ignores other validation errors."""
        error = PrefactorValidationError("Bad agent_id", "invalid_value", 400, {})

        assert prompt_version_missing_error(error) is None

    def test_ignores_other_errors(self):
        """Ignores errors that aren't Prefactor API errors or have other codes."""
        assert prompt_version_missing_error(RuntimeError("prompt")) is None
        assert (
            prompt_version_missing_error(
                PrefactorApiError("prompt", "internal_error", 500)
            )
            is None
        )


class TestCreateAgentInstancePromptVersion:
    """Tests for the prompt version on a created agent instance."""

    @pytest.mark.asyncio
    async def test_handle_carries_the_prompt_version(self):
        """Keeps the prompt version Prefactor returned on the handle."""
        version = _prompt_version({"system_prompt": "Stored system"})
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=version)
        )

        handle = await _create_instance(instances)

        assert handle.id == "inst-1"
        assert handle.prompt_version is version
        prompt = handle.agent_prompt()
        assert prompt.prompt_version is version
        assert prompt.system_prompt == "Stored system"
        assert prompt.user_message is None

    @pytest.mark.asyncio
    async def test_agent_that_is_not_prompt_managed_has_no_prompt_version(self):
        """Has no prompt version or stored prompts when not prompt_managed."""
        instances = _StubAgentInstances(
            result=SimpleNamespace(id="inst-1", agent_prompt_version=None)
        )

        handle = await _create_instance(instances)

        assert handle.prompt_version is None
        prompt = handle.agent_prompt()
        assert prompt.prompt_version is None
        assert prompt.system_prompt is None

    @pytest.mark.asyncio
    async def test_missing_prompt_version_raises_a_clear_error(self):
        """Raises AgentPromptVersionMissingError for a missing prompt version."""
        error = PrefactorValidationError(
            MISSING_MESSAGE, "agent_prompt_version_missing", 400, {}
        )
        instances = _StubAgentInstances(error=error)

        with pytest.raises(AgentPromptVersionMissingError) as raised:
            await _create_instance(instances)

        assert raised.value.cause is error

    @pytest.mark.asyncio
    async def test_other_register_errors_are_raised_unchanged(self):
        """Raises other register errors as they are."""
        error = PrefactorApiError("Server error", "internal_error", 500)
        instances = _StubAgentInstances(error=error)

        with pytest.raises(PrefactorApiError) as raised:
            await _create_instance(instances)

        assert raised.value is error

    @pytest.mark.asyncio
    async def test_unreadable_prompt_version_raises_a_load_error(self):
        """Raises AgentPromptLoadError when the prompt version can't be read."""
        try:
            AgentPromptVersion.model_validate({"id": "apv-1"})
        except ValidationError as exc:
            validation_error = exc
        error = PrefactorResponseContractError(
            "Invalid agent_prompt_version in response for agent_instances.register",
            cause=validation_error,
        )
        instances = _StubAgentInstances(error=error)

        with pytest.raises(AgentPromptLoadError) as raised:
            await _create_instance(instances)

        assert not isinstance(raised.value, AgentPromptVersionMissingError)
        assert raised.value.cause is error
        assert raised.value.__cause__ is error
        assert str(raised.value).startswith(
            "Could not load the agent prompt from Prefactor: "
        )

    @pytest.mark.asyncio
    async def test_other_unreadable_responses_are_raised_unchanged(self):
        """Raises an unreadable instance in the response as it is."""
        error = PrefactorResponseContractError(
            "Invalid response payload for agent_instances.register",
            cause=ValueError("bad"),
        )
        instances = _StubAgentInstances(error=error)

        with pytest.raises(PrefactorResponseContractError) as raised:
            await _create_instance(instances)

        assert raised.value is error
