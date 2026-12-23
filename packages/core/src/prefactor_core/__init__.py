"""Public API for prefactor-core.

This module exports the main classes and functions for the prefactor-core SDK.
"""

from __future__ import annotations

from ._version import __version__
from .client import PrefactorCoreClient
from .config import PrefactorCoreConfig, QueueConfig
from .context_stack import SpanContextStack
from .exceptions import (
    AgentPromptLoadError,
    AgentPromptVersionMissingError,
    ClientAlreadyInitializedError,
    ClientNotInitializedError,
    InstanceNotFoundError,
    OperationError,
    PrefactorCoreError,
    PrefactorTelemetryFailureError,
    PrefactorTerminatedError,
    SpanNotFoundError,
)
from .managers.agent_instance import AgentInstanceHandle
from .models import AgentInstance, Span
from .operations import Operation, OperationType
from .prompt import (
    AgentPrompt,
    ToolDescription,
    ToolDescriptionApplier,
)
from .queue import InMemoryQueue, Queue, QueueClosedError, TaskExecutor
from .runtime import build_runtime_environment
from .schema_registry import SchemaRegistry
from .span_context import SpanContext
from .utils import (
    generate_idempotency_key,
    validate_idempotency_key,
    warn_missing_adaptor_config,
)

__all__ = [
    # Client
    "PrefactorCoreClient",
    # Config
    "PrefactorCoreConfig",
    "QueueConfig",
    # Context
    "SpanContext",
    "SpanContextStack",
    # Exceptions
    "PrefactorCoreError",
    "ClientNotInitializedError",
    "ClientAlreadyInitializedError",
    "OperationError",
    "InstanceNotFoundError",
    "SpanNotFoundError",
    "PrefactorTelemetryFailureError",
    "PrefactorTerminatedError",
    "AgentPromptLoadError",
    "AgentPromptVersionMissingError",
    # Prompts
    "AgentPrompt",
    "ToolDescription",
    "ToolDescriptionApplier",
    # Models
    "AgentInstance",
    "Span",
    # Operations
    "Operation",
    "OperationType",
    # Queue
    "Queue",
    "QueueClosedError",
    "InMemoryQueue",
    "TaskExecutor",
    # Handle
    "AgentInstanceHandle",
    # Runtime
    "build_runtime_environment",
    # Schema Registry
    "SchemaRegistry",
    # Utils
    "generate_idempotency_key",
    "validate_idempotency_key",
    "warn_missing_adaptor_config",
    "__version__",
]
