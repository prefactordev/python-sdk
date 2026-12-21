"""Prompts and tool descriptions stored in Prefactor for an agent run.

When an agent is prompt_managed, Prefactor returns the prompt version a run
must use when the run registers. :class:`AgentPrompt` combines that prompt
version with the prompts in the agent's code, which fill anything the prompt
version doesn't have.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict, TypeVar

from prefactor_http.exceptions import PrefactorApiError

from .exceptions import AgentPromptVersionMissingError

if TYPE_CHECKING:
    from prefactor_http.models.agent_prompt_version import AgentPromptVersion

ToolsT = TypeVar("ToolsT")

PROMPT_VERSION_MISSING_CODE = "agent_prompt_version_missing"
"""Error code Prefactor returns when a prompt_managed agent has no prompt version."""


class AgentPromptFallback(TypedDict, total=False):
    """Prompts in the agent's code.

    They are used when the agent is not prompt_managed, when its prompt
    version doesn't have them, or when Prefactor can't be reached.

    Attributes:
        system_prompt: System prompt in code.
        user_message: First user message in code.
    """

    system_prompt: str | None
    user_message: str | None


@dataclass(frozen=True)
class ToolDescription:
    """A tool's stored descriptions, ready to apply to a tool in code.

    Attributes:
        description: Tool description, or None to keep the one in code.
        parameters: Descriptions of top-level parameters, keyed by parameter
            name. A parameter that isn't here keeps the description in code.
    """

    description: str | None = None
    parameters: Mapping[str, str] = field(default_factory=dict)


ToolDescriptionApplier = Callable[[Any, Mapping[str, ToolDescription]], Any]
"""Applies stored tool descriptions to integration-specific tool objects."""


@dataclass(frozen=True)
class AgentPrompt:
    """The prompts and tool descriptions an agent runs with.

    Stored values come from the prompt version Prefactor gave the run. The
    prompts from code fill anything the prompt version doesn't have.

    Attributes:
        prompt_version_id: ID of the stored prompt version, or None when only
            the prompts in code are in use.
        version_number: Number of the stored prompt version, or None when only
            the prompts in code are in use.
        system_prompt: System prompt to run with, or None when neither
            Prefactor nor the code has one.
        user_message: First user message to run with, or None when neither
            Prefactor nor the code has one.
        tool_descriptions: Stored tool descriptions, keyed by tool name.
    """

    prompt_version_id: str | None
    version_number: int | None
    system_prompt: str | None
    user_message: str | None
    tool_descriptions: Mapping[str, ToolDescription]
    _tool_applier: ToolDescriptionApplier | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def from_prompt_version(
        cls,
        prompt_version: AgentPromptVersion | None,
        fallback: AgentPromptFallback | None = None,
        tool_applier: ToolDescriptionApplier | None = None,
    ) -> AgentPrompt:
        """Combine a stored prompt version with the prompts in code.

        Args:
            prompt_version: The prompt version Prefactor returned when it
                registered the run, or None when the agent is not
                prompt_managed.
            fallback: Prompts in code, used for anything the prompt version
                doesn't have.
            tool_applier: Integration-specific function that applies stored
                tool descriptions to tool objects. Used by :meth:`tools`.

        Returns:
            The prompts to run with.
        """
        fallback = fallback or {}
        content = prompt_version.content if prompt_version is not None else None
        system_prompt = content.system_prompt if content is not None else None
        user_message = content.user_message if content is not None else None

        tool_descriptions: dict[str, ToolDescription] = {}
        for tool in content.tools if content is not None else []:
            tool_descriptions[tool.name] = ToolDescription(
                description=tool.description,
                parameters={
                    parameter.name: parameter.description
                    for parameter in tool.parameters
                    if parameter.description is not None
                },
            )

        return cls(
            prompt_version_id=(
                prompt_version.id if prompt_version is not None else None
            ),
            version_number=(
                prompt_version.version_number if prompt_version is not None else None
            ),
            system_prompt=(
                system_prompt
                if system_prompt is not None
                else fallback.get("system_prompt")
            ),
            user_message=(
                user_message
                if user_message is not None
                else fallback.get("user_message")
            ),
            tool_descriptions=tool_descriptions,
            _tool_applier=tool_applier,
        )

    def tools(self, tools: ToolsT) -> ToolsT:
        """Return copies of ``tools`` with the stored descriptions applied.

        Tools are matched by name and parameters by top-level name. Anything
        without a stored description keeps the description in code. The
        tools passed in are not changed.

        Args:
            tools: Tools in the form the integration uses.

        Returns:
            Copies of the tools with the stored descriptions applied.

        Raises:
            NotImplementedError: If the integration that created this prompt
                doesn't support stored tool descriptions.
        """
        if self._tool_applier is None:
            raise NotImplementedError(
                "This Prefactor integration does not support stored tool descriptions."
            )
        return self._tool_applier(tools, self.tool_descriptions)


def prompt_version_missing_error(
    error: BaseException,
) -> AgentPromptVersionMissingError | None:
    """Recognise Prefactor refusing to register a run with no prompt version.

    Args:
        error: An error raised while registering an agent instance.

    The error is recognised by its ``agent_prompt_version_missing`` code only.
    The message text is kept on the result but isn't used to recognise it.

    Returns:
        An :class:`AgentPromptVersionMissingError` when ``error`` is Prefactor
        refusing to register a run of a prompt_managed agent that has no
        prompt version in its environment, otherwise None.
    """
    if not isinstance(error, PrefactorApiError):
        return None
    if error.code != PROMPT_VERSION_MISSING_CODE:
        return None
    return AgentPromptVersionMissingError(
        f"Prefactor did not register the run: {error}",
        cause=error,
    )


__all__ = [
    "PROMPT_VERSION_MISSING_CODE",
    "AgentPrompt",
    "AgentPromptFallback",
    "ToolDescription",
    "ToolDescriptionApplier",
    "prompt_version_missing_error",
]
