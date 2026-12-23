"""Prompts and tool descriptions stored in Prefactor for an agent run.

When a run registers with execution_mode "prompt_managed", Prefactor returns
the prompt version the run must use. :class:`AgentPrompt` exposes that prompt
version's values as they are stored.

The SDK has no built-in fallback. If Prefactor can't give a run its prompt,
the run should not go ahead. A caller who chooses to run anyway catches the
error and supplies its own prompt, and the run won't be recorded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from prefactor_http.exceptions import PrefactorApiError, PrefactorResponseContractError
from prefactor_http.models.agent_prompt_version import AgentPromptVersion
from pydantic import ValidationError

from .exceptions import AgentPromptLoadError, AgentPromptVersionMissingError

ToolsT = TypeVar("ToolsT")

PROMPT_VERSION_MISSING_CODE = "agent_prompt_version_missing"
"""Error code Prefactor returns when a prompt_managed run has no prompt version."""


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
    """The prompts and tool descriptions stored for an agent run.

    Values are exactly as stored in the prompt version Prefactor gave the
    run. Any of them may be None or empty, either because the prompt version
    doesn't have it or because the run didn't register as prompt_managed. Use
    your own value in that case, for example ``prompt.system_prompt or MY_PROMPT``.

    Attributes:
        prompt_version: The prompt version Prefactor returned when it
            registered the run, or None when the run isn't prompt_managed.
        system_prompt: Stored system prompt, or None.
        user_message: Stored first user message, or None.
        tool_descriptions: Stored tool descriptions, keyed by tool name.
    """

    prompt_version: AgentPromptVersion | None
    system_prompt: str | None
    user_message: str | None
    tool_descriptions: Mapping[str, ToolDescription]
    _tool_applier: ToolDescriptionApplier | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def prompt_version_id(self) -> str | None:
        """ID of the stored prompt version, or None when there isn't one."""
        return self.prompt_version.id if self.prompt_version is not None else None

    @property
    def version_number(self) -> int | None:
        """Number of the stored prompt version, or None when there isn't one."""
        if self.prompt_version is None:
            return None
        return self.prompt_version.version_number

    @classmethod
    def from_prompt_version(
        cls,
        prompt_version: AgentPromptVersion | None,
        tool_applier: ToolDescriptionApplier | None = None,
    ) -> AgentPrompt:
        """Build the prompt for a run from its stored prompt version.

        Args:
            prompt_version: The prompt version Prefactor returned when it
                registered the run, or None when the run isn't
                prompt_managed.
            tool_applier: Integration-specific function that applies stored
                tool descriptions to tool objects. Used by :meth:`tools`.

        Returns:
            The stored prompts and tool descriptions.
        """
        content = prompt_version.content if prompt_version is not None else None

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
            prompt_version=prompt_version,
            system_prompt=content.system_prompt if content is not None else None,
            user_message=content.user_message if content is not None else None,
            tool_descriptions=tool_descriptions,
            _tool_applier=tool_applier,
        )

    def tools(self, tools: ToolsT) -> ToolsT:
        """Return copies of ``tools`` with the stored descriptions applied.

        Tools are matched by name and parameters by top-level name. Anything
        without a stored description keeps the description in code. The tools
        passed in are not changed. When there is no prompt version, because
        the run isn't prompt_managed, ``tools`` is returned as it is.

        Args:
            tools: Tools in the form the integration uses.

        Returns:
            Copies of the tools with the stored descriptions applied, or
            ``tools`` itself when there is no prompt version.

        Raises:
            NotImplementedError: If there is a prompt version and the
                integration that created this prompt doesn't support stored
                tool descriptions.
        """
        if self.prompt_version is None:
            return tools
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
        refusing to register a prompt_managed run that has no prompt version
        in its environment, otherwise None.
    """
    if not isinstance(error, PrefactorApiError):
        return None
    if error.code != PROMPT_VERSION_MISSING_CODE:
        return None
    return AgentPromptVersionMissingError(
        f"Prefactor did not register the run: {error}",
        cause=error,
    )


def agent_prompt_load_error(error: BaseException) -> AgentPromptLoadError | None:
    """Recognise a register error that means the prompt couldn't be loaded.

    Args:
        error: An error raised while registering an agent instance.

    Returns:
        An :class:`AgentPromptVersionMissingError` when the run is
        prompt_managed and has no prompt version, an
        :class:`AgentPromptLoadError` when Prefactor returned a prompt
        version that can't be read, otherwise None.
    """
    missing = prompt_version_missing_error(error)
    if missing is not None:
        return missing
    if (
        isinstance(error, PrefactorResponseContractError)
        and isinstance(error.cause, ValidationError)
        and error.cause.title == AgentPromptVersion.__name__
    ):
        return AgentPromptLoadError(
            f"Could not load the agent prompt from Prefactor: {error}",
            cause=error,
        )
    return None


__all__ = [
    "PROMPT_VERSION_MISSING_CODE",
    "AgentPrompt",
    "ToolDescription",
    "ToolDescriptionApplier",
    "agent_prompt_load_error",
    "prompt_version_missing_error",
]
