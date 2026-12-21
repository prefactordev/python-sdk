"""AgentPromptVersion data models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator


class AgentPromptVersionToolParameter(BaseModel):
    """A tool parameter's description as stored in an agent prompt version.

    Attributes:
        name: Parameter name, as in the agent's code
        description: Parameter description, or None to keep the description
            in the agent's code
    """

    name: str
    description: str | None = None


class AgentPromptVersionTool(BaseModel):
    """A tool's descriptions as stored in an agent prompt version.

    The tool itself and its input schema stay in the agent's code.

    Attributes:
        name: Tool name, as in the agent's code
        description: Tool description, or None to keep the description in
            the agent's code
        parameters: Descriptions of the tool's top-level parameters
    """

    name: str
    description: str | None = None
    parameters: list[AgentPromptVersionToolParameter] = []

    @field_validator("parameters", mode="before")
    @classmethod
    def _null_parameters_to_empty(cls, value: object) -> object:
        return [] if value is None else value


class AgentPromptVersionContent(BaseModel):
    """The content of an agent prompt version.

    A field that is None keeps what the agent's code has.

    Attributes:
        system_prompt: System prompt
        user_message: First user message, for an agent that runs from one
            fixed message
        tools: Descriptions of the agent's tools
    """

    system_prompt: str | None = None
    user_message: str | None = None
    tools: list[AgentPromptVersionTool] = []

    @field_validator("tools", mode="before")
    @classmethod
    def _null_tools_to_empty(cls, value: object) -> object:
        return [] if value is None else value


class AgentPromptVersion(BaseModel):
    """An agent prompt version.

    Attributes:
        type: Resource type (always "agent_prompt_version")
        id: Prompt version ID
        account_id: Account ID
        agent_id: Agent ID
        version_number: Version number, starting at 1 for each agent
        content_sha256: Lowercase hex SHA-256 of the stored content
        content: The stored prompts and tool descriptions
        inserted_at: When the prompt version was created
        created_by_admin_user_id: Person who created the prompt version in
            the web app
        created_by_api_token_id: API token that created the prompt version
    """

    type: Literal["agent_prompt_version"] = "agent_prompt_version"
    id: str
    account_id: str | None = None
    agent_id: str
    version_number: int
    content_sha256: str
    content: AgentPromptVersionContent
    inserted_at: datetime | None = None
    created_by_admin_user_id: str | None = None
    created_by_api_token_id: str | None = None
