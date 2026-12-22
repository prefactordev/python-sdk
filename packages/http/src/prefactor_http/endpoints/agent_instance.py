"""AgentInstance endpoint client."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from prefactor_http.exceptions import PrefactorResponseContractError
from prefactor_http.models.agent_instance import (
    AgentInstance,
    AgentInstanceRecordQuality,
    FinishInstanceRequest,
    RegisteredAgentInstance,
)
from prefactor_http.models.agent_prompt_version import AgentPromptVersion
from prefactor_http.models.base import ApiResponse
from prefactor_http.models.types import FinishStatus, InstancePurpose

if TYPE_CHECKING:
    from prefactor_http.client import PrefactorHttpClient


def _validate_idempotency_key(key: str) -> None:
    """Validate that an idempotency key is at most 64 characters.

    Args:
        key: The idempotency key to validate.

    Raises:
        ValueError: If the key exceeds 64 characters.
    """
    if len(key) > 64:
        raise ValueError(
            f"Idempotency key must be at most 64 characters, got {len(key)}"
        )


class AgentInstanceClient:
    """Client for AgentInstance POST endpoints.

    Provides methods to interact with agent instances including:
    - register: Create a new agent instance
    - start: Mark an instance as started
    - finish: Mark an instance as finished
    """

    def __init__(self, http_client: "PrefactorHttpClient"):
        """Initialize the client.

        Args:
            http_client: The main HTTP client instance.
        """
        self._client = http_client

    def _parse_response(self, response: dict, operation: str) -> AgentInstance:
        """Parse a typed API response and wrap schema mismatches."""
        try:
            api_response = ApiResponse[AgentInstance](**response)
        except ValidationError as exc:
            raise PrefactorResponseContractError(
                f"Invalid response payload for {operation}",
                cause=exc,
            ) from exc
        return api_response.details

    def _parse_register_response(self, response: dict) -> RegisteredAgentInstance:
        """Parse a register response, including its agent prompt version."""
        instance = self._parse_response(response, "agent_instances.register")
        try:
            prompt_version = response.get("agent_prompt_version")
            return RegisteredAgentInstance(
                **instance.model_dump(),
                agent_prompt_version=(
                    None
                    if prompt_version is None
                    else AgentPromptVersion.model_validate(prompt_version)
                ),
            )
        except ValidationError as exc:
            raise PrefactorResponseContractError(
                "Invalid agent_prompt_version in response for agent_instances.register",
                cause=exc,
            ) from exc

    async def register(
        self,
        agent_version: dict,
        agent_schema_version: dict,
        agent_id: str | None = None,
        environment_id: str | None = None,
        id: str | None = None,
        idempotency_key: str | None = None,
        update_current_version: bool = True,
        purpose: InstancePurpose | None = None,
        external_identifier: str | None = None,
    ) -> RegisteredAgentInstance:
        """Register a new agent instance.

        POST /api/v1/agent_instance/register

        Args:
            agent_id: Agent ID. Omit when using a deployment-scoped token.
            agent_version: Version info dict with name, external_identifier,
                description and execution_mode. Set execution_mode to
                ``"prompt_managed"`` to get the stored prompt version back;
                the API defaults it to ``"remote"``.
            agent_schema_version: Schema version dict with external_identifier
                and span type definitions (span_type_schemas, span_schemas,
                and/or span_result_schemas)
            environment_id: Environment to deploy into. Required when using an
                account-scoped token; omit when using a deployment-scoped token
            id: Optional custom ID for the instance
            external_identifier: Optional external identifier for this agent
                instance in an external system (unique per agent)
            idempotency_key: Optional idempotency key
            update_current_version: Whether to update the deployment's pinned
                version (defaults to True)
            purpose: Why this instance ran — ``"live"``, ``"smoke_test"``,
                or ``"eval"``. Omitted (None) lets the API default to ``"live"``.

        Returns:
            The created agent instance, with the prompt version it must use
            in ``agent_prompt_version``. That is None unless
            ``agent_version["execution_mode"]`` is ``"prompt_managed"``.

        Raises:
            PrefactorApiError: On API errors, including when execution_mode
                is prompt_managed and the environment has no prompt version
                (code ``agent_prompt_version_missing``)
            PrefactorValidationError: On validation errors
        """
        if idempotency_key is not None:
            _validate_idempotency_key(idempotency_key)

        payload: dict[str, Any] = {
            "agent_version": agent_version,
            "agent_schema_version": agent_schema_version,
            "update_current_version": update_current_version,
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
        if environment_id is not None:
            payload["environment_id"] = environment_id
        if id is not None:
            payload["id"] = id
        if idempotency_key is not None:
            payload["idempotency_key"] = idempotency_key
        if purpose is not None:
            payload["purpose"] = purpose
        if external_identifier is not None:
            payload["external_identifier"] = external_identifier

        response = await self._client.request(
            "POST",
            "/api/v1/agent_instance/register",
            json_data=payload,
        )

        return self._parse_register_response(response)

    async def start(
        self,
        agent_instance_id: str,
        timestamp: datetime | None = None,
        idempotency_key: str | None = None,
    ) -> AgentInstance:
        """Mark an agent instance as started.

        POST /api/v1/agent_instance/{agent_instance_id}/start

        Args:
            agent_instance_id: The instance ID
            timestamp: Optional start time (defaults to now)
            idempotency_key: Optional idempotency key

        Returns:
            The updated agent instance

        Raises:
            PrefactorNotFoundError: If instance not found
            PrefactorApiError: On other errors
        """
        if idempotency_key is not None:
            _validate_idempotency_key(idempotency_key)

        payload = {"timestamp": timestamp.isoformat() if timestamp else None}
        if idempotency_key is not None:
            payload["idempotency_key"] = idempotency_key

        response = await self._client.request(
            "POST",
            f"/api/v1/agent_instance/{agent_instance_id}/start",
            json_data=payload,
        )

        return self._parse_response(response, "agent_instances.start")

    async def finish(
        self,
        agent_instance_id: str,
        status: FinishStatus | None = None,
        timestamp: datetime | None = None,
        idempotency_key: str | None = None,
    ) -> AgentInstance:
        """Mark an agent instance as finished.

        POST /api/v1/agent_instance/{agent_instance_id}/finish

        Args:
            agent_instance_id: The instance ID
            status: Optional finish status (complete, failed, cancelled)
            timestamp: Optional finish time (defaults to now)
            idempotency_key: Optional idempotency key

        Returns:
            The updated agent instance

        Raises:
            PrefactorNotFoundError: If instance not found
            PrefactorApiError: On other errors
        """
        if idempotency_key is not None:
            _validate_idempotency_key(idempotency_key)

        finish_request = FinishInstanceRequest(
            status=status,
            timestamp=timestamp.isoformat() if timestamp else None,
            idempotency_key=idempotency_key,
        )

        response = await self._client.request(
            "POST",
            f"/api/v1/agent_instance/{agent_instance_id}/finish",
            json_data=finish_request.model_dump(exclude_none=True),
        )

        return self._parse_response(response, "agent_instances.finish")

    async def get(self, agent_instance_id: str) -> AgentInstance:
        """Fetch an agent instance by ID.

        GET /api/v1/agent_instance/{agent_instance_id}

        Args:
            agent_instance_id: The instance ID to fetch.

        Returns:
            The agent instance.

        Raises:
            PrefactorNotFoundError: If instance not found.
            PrefactorApiError: On other errors.
        """
        response = await self._client.request(
            "GET",
            f"/api/v1/agent_instance/{agent_instance_id}",
        )
        return self._parse_response(response, "agent_instances.get")

    async def record_quality(
        self,
        agent_instance_id: str,
        name: str,
        payload: dict | None = None,
        idempotency_key: str | None = None,
    ) -> AgentInstance:
        """Record a quality payload on an agent instance.

        POST /api/v1/agent_instance/{agent_instance_id}/record_quality

        Sets or clears one named quality payload. A null ``payload`` removes
        that name from the stored map. Other names are left unchanged.

        Args:
            agent_instance_id: The instance ID.
            name: Quality schema name (key in the agent schema version
                quality_schemas).
            payload: Quality payload for this name, or None to remove the
                recorded payload for this name.
            idempotency_key: Optional idempotency key.

        Returns:
            The updated agent instance.

        Raises:
            PrefactorNotFoundError: If instance not found.
            PrefactorApiError: On other errors.
        """
        if idempotency_key is not None:
            _validate_idempotency_key(idempotency_key)

        record_request = AgentInstanceRecordQuality(name=name, payload=payload)

        req_payload: dict = record_request.model_dump()
        if idempotency_key is not None:
            req_payload["idempotency_key"] = idempotency_key

        response = await self._client.request(
            "POST",
            f"/api/v1/agent_instance/{agent_instance_id}/record_quality",
            json_data=req_payload,
        )

        return self._parse_response(response, "agent_instances.record_quality")
