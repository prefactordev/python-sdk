"""Shared type definitions for Prefactor API models."""

from __future__ import annotations

from typing import Literal

AgentStatus = Literal[
    "pending", "active", "complete", "failed", "cancelled", "terminated"
]
FinishStatus = Literal["complete", "failed", "cancelled"]
InstancePurpose = Literal["live", "smoke_test", "eval"]
ExecutionMode = Literal["remote", "prompt_managed"]
"""How an agent version runs.

``"prompt_managed"`` when the calling code uses the prompt version Prefactor
returns, ``"remote"`` when its prompt is in its own code.
"""
