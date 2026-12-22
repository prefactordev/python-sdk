"""LangChain middleware for automatic tracing via prefactor-core."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, AsyncContextManager, Callable, cast

from langchain.agents.middleware import AgentMiddleware
from prefactor_core import (
    AgentInstanceHandle,
    AgentPrompt,
    AgentPromptLoadError,
    PrefactorCoreClient,
    PrefactorCoreConfig,
    PrefactorTelemetryFailureError,
    PrefactorTerminatedError,
    SchemaRegistry,
    SpanContext,
    warn_missing_adaptor_config,
)
from prefactor_http.config import HttpClientConfig
from prefactor_http.models.types import ExecutionMode

if TYPE_CHECKING:
    pass

from . import payloads
from ._version import PACKAGE_NAME as LANGCHAIN_PACKAGE_NAME
from ._version import PACKAGE_VERSION as LANGCHAIN_PACKAGE_VERSION
from .metadata_extractor import extract_token_usage
from .schemas import LangChainToolSchemaConfig, register_langchain_schemas
from .spans import AgentSpan, LLMSpan, ToolSpan
from .tool_descriptions import apply_tool_descriptions

logger = logging.getLogger("prefactor_langchain.middleware")
LANGCHAIN_SDK_HEADER_ENTRY = f"{LANGCHAIN_PACKAGE_NAME}@{LANGCHAIN_PACKAGE_VERSION}"


def _raise_if_telemetry_failure(error: BaseException) -> None:
    """Re-raise latched core telemetry failures through provider hooks."""
    if isinstance(error, PrefactorTelemetryFailureError):
        raise error


class PrefactorMiddleware(AgentMiddleware):
    """LangChain middleware for automatic tracing.

    This middleware integrates with LangChain's middleware system to automatically
    create and emit spans for agent execution, LLM calls, and tool executions.

    Three usage patterns are supported:

    1. **Pre-configured Client** (recommended): Pass a pre-configured client for
       full control over settings. The user is responsible for client lifecycle.

    2. **Pre-configured Instance**: Pass an existing `AgentInstanceHandle` to share
       a single instance between the LangChain middleware and other parts of your
       program. Use this when you need to create spans outside of the LangChain
       agent (e.g. for custom pre/post-processing steps). The caller owns the
       instance lifecycle and must call ``instance.finish()`` themselves.

    3. **Factory Pattern**: Use `from_config()` for quick setup. The middleware
       owns both client and agent instance lifecycle.

    Example - Pre-configured Client:
        from prefactor_core import PrefactorCoreClient, PrefactorCoreConfig
        from prefactor_http.config import HttpClientConfig

        # Configure and initialize client yourself
        http_config = HttpClientConfig(api_url="...", api_token="...")
        config = PrefactorCoreConfig(http_config=http_config)
        client = PrefactorCoreClient(config)
        await client.initialize()

        # Create middleware with pre-configured client
        middleware = PrefactorMiddleware(
            client=client,
            agent_id="my-agent",
            agent_name="My Agent",
        )

        # User must close both middleware and client
        await middleware.close()  # Only closes agent instance
        await client.close()  # User closes their own client

    Example - Pre-configured Instance (spans outside the agent):
        from prefactor_core import PrefactorCoreClient, PrefactorCoreConfig
        from prefactor_http.config import HttpClientConfig

        http_config = HttpClientConfig(api_url="...", api_token="...")
        config = PrefactorCoreConfig(http_config=http_config)
        client = PrefactorCoreClient(config)
        await client.initialize()

        instance = await client.create_agent_instance(agent_id="my-agent")
        await instance.start()

        # Share the same instance with the middleware AND your own code
        middleware = PrefactorMiddleware(instance=instance)

        # Instrument your own code with the same instance
        async with instance.span("custom:preprocessing") as ctx:
            ctx.set_result({"step": "preprocess", "status": "ok"})

        # Run your LangChain agent (middleware traces it automatically)
        result = agent.invoke({"messages": [...]})

        # Caller is responsible for cleanup
        await instance.finish()
        await client.close()

    Example - Factory Pattern:
        middleware = PrefactorMiddleware.from_config(
            api_url="https://app.prefactorai.com",
            api_token="my-token",
            agent_id="my-agent",
            agent_name="My Agent",
        )

        # Middleware manages both client and agent instance
        await middleware.close()  # Closes both
    """

    def _set_sdk_header_entry(
        self, owner: PrefactorCoreClient | AgentInstanceHandle
    ) -> None:
        """Attach the LangChain SDK header entry to the underlying core client."""
        if isinstance(owner, PrefactorCoreClient) or hasattr(owner, "_initialized"):
            client = cast(PrefactorCoreClient, owner)
        elif isinstance(owner, AgentInstanceHandle) or hasattr(owner, "_client"):
            client = cast(AgentInstanceHandle, owner)._client
        else:
            client = cast(PrefactorCoreClient, owner)

        had_header = client._sdk_header_entry == LANGCHAIN_SDK_HEADER_ENTRY
        client._set_sdk_header_entry(LANGCHAIN_SDK_HEADER_ENTRY)

        if not had_header and isinstance(owner, AgentInstanceHandle):
            warn_missing_adaptor_config(
                owner.id,
                "middleware",
                "PrefactorMiddleware.create_client(config)",
            )

    @staticmethod
    def create_client(
        config: PrefactorCoreConfig,
    ) -> PrefactorCoreClient:
        """Create a PrefactorCoreClient configured for use with this adaptor.

        Use this when you need to manage the client and instance lifecycle
        yourself (e.g. to share a client between the middleware and eval code)
        instead of letting :meth:`from_config` manage them for you.

        Args:
            config: Core configuration for the client.

        Returns:
            A PrefactorCoreClient ready for ``await client.initialize()``.

        Example:
            config = PrefactorCoreConfig(http_config=...)
            client = PrefactorMiddleware.create_client(config)
            await client.initialize()

            instance = await client.create_agent_instance(
                agent_id="my-agent",
                agent_version={"name": "My Agent"},
                agent_schema_version=...,
            )
            middleware = PrefactorMiddleware(instance=instance)
        """
        return PrefactorCoreClient(config, sdk_header_entry=LANGCHAIN_SDK_HEADER_ENTRY)

    def __init__(
        self,
        client: PrefactorCoreClient | None = None,
        agent_id: str | None = None,
        agent_name: str | None = None,
        instance: AgentInstanceHandle | None = None,
        tool_schemas: Mapping[str, LangChainToolSchemaConfig | Mapping[str, Any]]
        | None = None,
        execution_mode: ExecutionMode = "remote",
    ):
        """Initialize the middleware with a pre-configured client or instance.

        Pass either ``client`` or ``instance``, but not both.

        Args:
            client: Pre-initialized PrefactorCoreClient instance. The middleware
                will lazily create its own AgentInstance from this client.
            agent_id: Agent identifier used when the middleware creates its own
                instance from ``client``. Ignored when ``instance`` is provided.
            agent_name: Optional human-readable agent name. Ignored when
                ``instance`` is provided.
            instance: An existing AgentInstanceHandle to use for all spans.
                When provided, the caller is responsible for the instance
                lifecycle (``start()`` / ``finish()``). ``client`` must be
                ``None`` when this is set.
            tool_schemas: Optional per-tool schema configuration for
                tool-specific span types.
            execution_mode: How the agent version runs, sent when the
                middleware registers a run. Use ``"prompt_managed"`` when the
                agent uses the prompt version from :meth:`agent_prompt`, and
                ``"remote"`` (the default) when its prompt is in your code.
                Ignored when ``instance`` is provided.

        Raises:
            ValueError: If neither or both of ``client`` and ``instance`` are
                provided, or if ``client`` is not yet initialized.
        """
        if instance is not None and client is not None:
            raise ValueError("Provide either 'client' or 'instance', not both.")

        if instance is not None:
            self._set_sdk_header_entry(instance)
            self._client = None
            self._agent_id = agent_id
            self._agent_name = agent_name
            self._execution_mode: ExecutionMode = execution_mode
            self._environment_id: str | None = None
            self._instance = instance
            self._owns_instance = False
            self._owns_client = False
            self._client_config: PrefactorCoreConfig | None = None
            self._agent_span_cm: AsyncContextManager[SpanContext] | None = None
            self._agent_span_context: SpanContext | None = None
            self._agent_span_id: str | None = None
            self._current_parent_span_id: str | None = None
            self._loop: asyncio.AbstractEventLoop | None = None
            self._pending_emit_futures: list[asyncio.Task[None]] = []
            self._pending_emit_error: Exception | None = None
            self._tool_span_types = (
                self._register_tool_schemas(None, tool_schemas) if tool_schemas else {}
            )
            self._get_termination_event = None
            self._init_lock: asyncio.Lock | None = None
            self._init_lock_loop: asyncio.AbstractEventLoop | None = None
            self._prompt_load_failed = False
            return

        if client is None:
            msg = (
                "Either 'client' or 'instance' is required"
                " - use PrefactorMiddleware.from_config() for quick setup"
            )
            raise ValueError(msg)

        if not hasattr(client, "_initialized") or not client._initialized:
            msg = (
                "Client must be initialized before being"
                " passed to middleware"
                " - call await client.initialize() first"
            )
            raise ValueError(msg)

        self._set_sdk_header_entry(client)
        self._client = client
        self._agent_id = agent_id
        self._agent_name = agent_name
        self._execution_mode = execution_mode
        self._environment_id = None

        self._instance: AgentInstanceHandle | None = None
        self._owns_instance = True
        self._owns_client = False
        self._client_config = None

        self._agent_span_cm: AsyncContextManager[SpanContext] | None = None
        self._agent_span_context: SpanContext | None = None
        self._agent_span_id: str | None = None
        self._current_parent_span_id: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending_emit_futures: list[asyncio.Task[None]] = []
        self._pending_emit_error: Exception | None = None
        self._tool_span_types = {}
        self._get_termination_event = None
        self._init_lock = None
        self._init_lock_loop = None
        self._prompt_load_failed = False

        if tool_schemas:
            self._tool_span_types = self._register_tool_schemas(client, tool_schemas)

    def _prefer_shutdown_error(
        self,
        current: Exception | None,
        new_error: Exception,
    ) -> Exception:
        """Choose which shutdown error to preserve.

        Prefers ``PrefactorTelemetryFailureError`` over non-telemetry errors and
        otherwise keeps the first observed exception.
        """
        if current is None:
            return new_error
        if isinstance(new_error, PrefactorTelemetryFailureError) and not isinstance(
            current,
            PrefactorTelemetryFailureError,
        ):
            return new_error
        return current

    def _throw_if_terminated(self) -> None:
        if self._get_termination_event is None:
            return
        event = self._get_termination_event()
        if event.is_set():
            monitor = (
                self._client._termination_monitor
                if self._client and hasattr(self._client, "_termination_monitor")
                else None
            )
            reason = monitor.termination_reason if monitor is not None else None
            raise PrefactorTerminatedError(reason)

    @classmethod
    def from_config(
        cls,
        api_url: str,
        api_token: str,
        agent_id: str | None = None,
        agent_name: str | None = None,
        environment_id: str | None = None,
        schema_registry: SchemaRegistry | None = None,
        include_langchain_schemas: bool = True,
        tool_schemas: Mapping[str, LangChainToolSchemaConfig | Mapping[str, Any]]
        | None = None,
        execution_mode: ExecutionMode = "remote",
    ) -> "PrefactorMiddleware":
        """Factory method to create middleware from configuration.

        This creates a client and middleware with the specified settings.
        The middleware owns the client and will auto-initialize it on first use.

        Args:
            api_url: The Prefactor API URL.
            api_token: The API token for authentication.
            agent_id: Optional agent identifier for categorization.
            agent_name: Optional human-readable agent name.
            environment_id: Optional environment identifier for scoping the agent.
            schema_registry: Optional SchemaRegistry for registering span schemas.
            include_langchain_schemas: If True and schema_registry is provided,
                automatically register LangChain-specific schemas.
            tool_schemas: Optional per-tool schema configuration for tool-specific
                span types.
            execution_mode: How the agent version runs, sent when the
                middleware registers a run. Use ``"prompt_managed"`` when the
                agent uses the prompt version from :meth:`agent_prompt`, and
                ``"remote"`` (the default) when its prompt is in your code.

        Returns:
            A configured PrefactorMiddleware instance with lazy initialization.

        Example:
            middleware = PrefactorMiddleware.from_config(
                api_url="https://app.prefactorai.com",
                api_token="my-token",
                agent_id="my-agent",
                agent_name="My Agent",
            )

            # Middleware auto-initializes on first use
            # Cleanup when done:
            await middleware.close()  # Closes both agent instance and client
        """
        http_config = HttpClientConfig(api_url=api_url, api_token=api_token)

        # Create or augment schema registry
        registry = schema_registry or SchemaRegistry()
        tool_span_types: dict[str, str] = {}
        if include_langchain_schemas or tool_schemas:
            tool_span_types = register_langchain_schemas(
                registry,
                tool_schemas=tool_schemas,
            )

        config = PrefactorCoreConfig(
            http_config=http_config,
            schema_registry=registry,
        )
        client = PrefactorCoreClient(
            config, sdk_header_entry=LANGCHAIN_SDK_HEADER_ENTRY
        )

        middleware = cls.__new__(cls)
        middleware._client = client
        middleware._agent_id = agent_id
        middleware._agent_name = agent_name
        middleware._execution_mode = execution_mode
        middleware._environment_id = environment_id
        middleware._instance = None
        middleware._owns_instance = True
        middleware._owns_client = True
        middleware._client_config = config
        middleware._agent_span_cm = None
        middleware._agent_span_context = None
        middleware._agent_span_id = None
        middleware._current_parent_span_id = None
        middleware._loop = None
        middleware._pending_emit_futures = []
        middleware._pending_emit_error = None
        middleware._tool_span_types = tool_span_types
        middleware._get_termination_event = None
        middleware._init_lock = None
        middleware._init_lock_loop = None
        middleware._prompt_load_failed = False
        logger.debug("PrefactorMiddleware created via from_config()")
        return middleware

    def _register_tool_schemas(
        self,
        client: PrefactorCoreClient | None,
        tool_schemas: Mapping[str, LangChainToolSchemaConfig | Mapping[str, Any]],
    ) -> dict[str, str]:
        """Register tool schemas into a client registry when available."""
        if client is None:
            return register_langchain_schemas(
                SchemaRegistry(),
                tool_schemas=tool_schemas,
            )

        registry = client._config.schema_registry
        if registry is None:
            registry = SchemaRegistry()
            client._config.schema_registry = registry

        return register_langchain_schemas(
            registry,
            tool_schemas=tool_schemas,
        )

    async def _ensure_initialized(self) -> AgentInstanceHandle:
        """Ensure the agent instance is initialized (lazily created if needed).

        Returns:
            The agent instance handle.

        Raises:
            ValueError: If client is not available.
        """
        instance = await self._get_or_register(skip_after_prompt_failure=False)
        assert instance is not None
        return instance

    async def _instance_for_tracing(self) -> AgentInstanceHandle | None:
        """Return the run to trace under, registering it if needed.

        Returns None when :meth:`agent_prompt` failed for this run, so the
        caller runs without tracing. Registering then would record the run
        against a prompt it didn't use, or fail again.
        """
        return await self._get_or_register(skip_after_prompt_failure=True)

    async def _get_or_register(
        self, *, skip_after_prompt_failure: bool
    ) -> AgentInstanceHandle | None:
        """Return the current run, or register one if there is none."""
        if self._instance is not None:
            return self._instance

        # Two first calls can run at the same time, for example agent_prompt()
        # and a hook. The lock makes the second one wait and reuse the run the
        # first one registers.
        async with self._get_init_lock():
            if self._instance is not None:
                return self._instance
            if skip_after_prompt_failure and self._prompt_load_failed:
                return None
            return await self._register_and_start()

    def _get_init_lock(self) -> asyncio.Lock:
        """Return the lock for first calls, made for the running event loop."""
        loop = asyncio.get_running_loop()
        if self._init_lock is None or self._init_lock_loop is not loop:
            self._init_lock = asyncio.Lock()
            self._init_lock_loop = loop
        return self._init_lock

    async def _register_and_start(self) -> AgentInstanceHandle:
        """Register a new run and start it.

        Returns:
            The agent instance handle.

        Raises:
            ValueError: If client is not available.
        """
        if self._client is None and self._client_config is not None:
            # close() closed the client this middleware owns, so open a new one
            # for the next run.
            self._client = PrefactorCoreClient(
                self._client_config, sdk_header_entry=LANGCHAIN_SDK_HEADER_ENTRY
            )
        if self._client is None:
            raise ValueError("Client is not available - middleware has been closed")

        # Initialize client if we own it (factory pattern)
        if self._owns_client and not self._client._initialized:
            await self._client.initialize()

        # Capture the event loop so sync hooks running in worker threads can
        # schedule coroutines back onto it via loop.call_soon_threadsafe().
        self._loop = asyncio.get_running_loop()

        # Derive a stable schema version ID from the registry + agent_name so
        # that the same configuration always maps to the same version
        # (idempotent across runs) and any change produces a new, distinct ID.
        agent_version_name = self._agent_name or "langchain-agent"
        if self._agent_id is None:
            schema_version_id = "langchain-deployment"
        else:
            schema_version_id = f"langchain-{self._agent_id}"
        if self._client._config.schema_registry is not None:
            raw = self._client._config.schema_registry.to_agent_schema_version(
                schema_version_id
            )
            digest = hashlib.sha1(
                json.dumps({"name": agent_version_name, **raw}, sort_keys=True).encode()
            ).hexdigest()[:8]
            if self._agent_id is None:
                schema_version_id = f"langchain-deployment-{digest}"
            else:
                schema_version_id = f"langchain-{self._agent_id}-{digest}"

        # Create agent instance.  agent_version fields are immutable once
        # stored by the API, so both name and external_identifier must be
        # derived deterministically from the schema content.
        instance = await self._client.create_agent_instance(
            agent_id=self._agent_id,
            agent_version={
                "name": agent_version_name,
                "external_identifier": schema_version_id,
            },
            agent_schema_version=None,  # Will use registry if available
            external_schema_version_id=schema_version_id,
            environment_id=self._environment_id,
            execution_mode=self._execution_mode,
        )

        # Keep the instance only once it has started, so a failed start
        # doesn't leave a half-set instance for later calls to reuse. The run
        # is registered by then, so finish it rather than leave it open.
        try:
            await instance.start()
        except BaseException:
            await self._finish_unstarted_instance(instance)
            raise
        self._instance = instance
        self._owns_instance = True
        if (
            self._client is not None
            and hasattr(self._client, "_termination_monitor")
            and self._client._termination_monitor is not None
        ):
            self._get_termination_event = (
                self._client._termination_monitor.get_termination_event
            )
        logger.debug("Initialized agent instance %s", self._instance.id)
        return self._instance

    async def _finish_unstarted_instance(self, instance: AgentInstanceHandle) -> None:
        """Finish a run that registered but failed to start, as far as possible.

        Finishing also clears the client's current instance. A failure here
        is logged, so the caller can raise the error from the failed start.
        """
        try:
            await instance.finish("failed")
        except Exception:
            logger.warning(
                "Could not finish agent instance %s after it failed to start",
                instance.id,
                exc_info=True,
            )

    async def ensure_initialized(self) -> AgentInstanceHandle:
        """Initialize the middleware and return the agent instance handle."""
        return await self._ensure_initialized()

    async def agent_prompt(self) -> AgentPrompt:
        """Register this run and return the prompt stored for it.

        Call this at the start of each run, before the agent's first model
        call. It registers the run with Prefactor, and the middleware's hooks
        then use that run rather than registering another.

        When the middleware's execution_mode is "prompt_managed", Prefactor
        returns the prompt version the run must use. Its values are returned
        as stored: any of them may be None, and all of them are when the
        execution_mode is "remote", so use your own value in that case, for
        example ``prompt.system_prompt or MY_PROMPT``. Use
        ``prompt.tools(tools)`` to apply stored tool descriptions to LangChain
        tools. With a given ``instance``, the prompt is the one that instance
        registered with.

        If this raises, don't run the agent: it doesn't have its current
        prompt. If you choose to run it anyway, catch the error and use your
        own prompt. The run won't be recorded: the middleware's hooks call
        the model and tools without tracing them, until :meth:`close` or the
        next call to this method.

        Returns:
            The stored prompts and tool descriptions.

        Raises:
            AgentPromptVersionMissingError: If the run is prompt_managed and
                the environment has no prompt version. It is a subclass of
                AgentPromptLoadError.
            AgentPromptLoadError: If the prompt can't be loaded for any other
                reason, such as a network, timeout, authentication or server
                error. The underlying error is its ``cause``.

        Example:
            prompt = await middleware.agent_prompt()
            agent = create_agent(
                model,
                tools=prompt.tools([lookup_order]),
                system_prompt=prompt.system_prompt or SYSTEM_PROMPT,
                middleware=[middleware],
            )
        """
        self._prompt_load_failed = False
        try:
            instance = await self._ensure_initialized()
        except AgentPromptLoadError:
            self._record_prompt_load_failure()
            raise
        except Exception as err:
            self._record_prompt_load_failure()
            detail = str(err) or type(err).__name__
            raise AgentPromptLoadError(
                f"Could not load the agent prompt from Prefactor: {detail}",
                cause=err,
            ) from err
        return instance.agent_prompt(tool_applier=apply_tool_descriptions)

    def _record_prompt_load_failure(self) -> None:
        """Stop tracing this run, because its prompt couldn't be loaded."""
        self._prompt_load_failed = True
        logger.warning(
            "agent_prompt() couldn't load the prompt, so this run won't be "
            "recorded in Prefactor"
        )

    async def close(self) -> None:
        """Close the middleware and cleanup resources.

        Awaits all in-flight span-emit tasks first, then finishes the agent
        instance (if we created it) and finally closes the client (if we
        created it). This ends the current run. The middleware can be used
        again: the next :meth:`agent_prompt` call or agent run registers a new
        run, and a middleware from :meth:`from_config` opens a new client for
        it. A given ``instance`` is left for its owner to finish.
        """
        self._get_termination_event = None
        self._prompt_load_failed = False
        captured_error: Exception | None = None
        pending_emit_error = self._pending_emit_error
        self._pending_emit_error = None
        if pending_emit_error is not None:
            captured_error = self._prefer_shutdown_error(
                captured_error,
                pending_emit_error,
            )

        # Drain any fire-and-forget span tasks scheduled by sync hooks.
        if self._pending_emit_futures:
            results = await asyncio.gather(
                *self._pending_emit_futures, return_exceptions=True
            )
            self._pending_emit_futures.clear()
            for result in results:
                if not isinstance(result, Exception):
                    continue
                captured_error = self._prefer_shutdown_error(
                    captured_error,
                    result,
                )

        pending_emit_error = self._pending_emit_error
        self._pending_emit_error = None
        if pending_emit_error is not None:
            captured_error = self._prefer_shutdown_error(
                captured_error,
                pending_emit_error,
            )

        if self._instance is not None and self._owns_instance:
            try:
                await self._instance.finish()
            except Exception as exc:
                captured_error = self._prefer_shutdown_error(captured_error, exc)
            finally:
                self._instance = None
                self._owns_instance = False

        if self._client is not None and self._owns_client:
            try:
                await self._client.close()
            except Exception as exc:
                captured_error = self._prefer_shutdown_error(captured_error, exc)
            finally:
                self._client = None

        if captured_error is not None:
            raise captured_error

    def _get_name_from_request(self, request: Any) -> str:
        """Extract model name from request for use as the span name.

        Args:
            request: The model request.

        Returns:
            Model name string, or 'llm' as fallback.
        """
        try:
            if hasattr(request, "model"):
                model = request.model
                return getattr(model, "model_name", getattr(model, "model", "llm"))
            return "llm"
        except Exception as e:
            logger.debug("Error extracting name from request: %s", e)
            return "llm"

    def _message_to_dict(self, message: Any) -> dict[str, Any]:
        """Convert a LangChain message to a compact dict."""
        return payloads.message_to_dict(message)

    def _extract_model_inputs(self, request: Any) -> dict[str, Any]:
        """Extract inputs from ModelRequest."""
        try:
            inputs: dict[str, Any] = {}
            if hasattr(request, "model"):
                model = request.model
                inputs["model"] = getattr(
                    model, "model_name", getattr(model, "model", None)
                )
            if hasattr(request, "messages") and request.messages:
                inputs["messages"] = [
                    self._message_to_dict(m) for m in request.messages
                ]
            if hasattr(request, "system_message") and request.system_message:
                inputs["system"] = getattr(request.system_message, "content", None)
            return inputs
        except Exception as e:
            logger.error("Error extracting model inputs: %s", e, exc_info=True)
            return {}

    def _extract_model_outputs(self, response: Any) -> dict[str, Any]:
        """Extract outputs from ModelResponse."""
        try:
            # ModelResponse has a .result list of messages
            if hasattr(response, "result") and response.result:
                messages = [self._message_to_dict(m) for m in response.result]
                return {"messages": messages}
            if hasattr(response, "content"):
                return {"content": response.content}
            return {}
        except Exception as e:
            logger.error("Error extracting model outputs: %s", e, exc_info=True)
            return {}

    def _extract_tool_inputs(self, request: Any) -> dict[str, Any]:
        """Extract inputs from tool request."""
        try:
            if hasattr(request, "tool_call"):
                tool_call = request.tool_call
                return {
                    "tool_name": tool_call.get("name", "unknown"),
                    "arguments": tool_call.get("args", {}),
                }
            if hasattr(request, "tool") and hasattr(request.tool, "name"):
                return {
                    "tool_name": getattr(request.tool, "name", "unknown"),
                    "arguments": getattr(request, "args", {}),
                }
            if hasattr(request, "name"):
                return {
                    "tool_name": request.name,
                    "arguments": getattr(
                        request, "input", getattr(request, "args", {})
                    ),
                }
            return {}
        except Exception as e:
            logger.error("Error extracting tool inputs: %s", e, exc_info=True)
            return {}

    def _extract_tool_output(self, response: Any) -> dict[str, Any]:
        """Extract output from tool response."""
        try:
            if hasattr(response, "content"):
                return {"output": response.content}
            return {"output": str(response)}
        except Exception as e:
            logger.error("Error extracting tool output: %s", e, exc_info=True)
            return {"output": str(response)}

    # Agent lifecycle hooks

    def _build_llm_params(self, span_data: Any) -> dict[str, Any]:
        """Build the payload (params) dict for an LLM span."""
        return payloads.build_llm_params(span_data)

    def _build_llm_result(self, span_data: Any) -> dict[str, Any]:
        """Build the result_payload dict for an LLM span."""
        return payloads.build_llm_result(span_data)

    def _build_tool_params(self, span_data: Any, schema_name: str) -> dict[str, Any]:
        """Build the payload (params) dict for a tool span."""
        return payloads.build_tool_params(span_data, schema_name)

    def _build_tool_result(self, span_data: Any) -> dict[str, Any]:
        """Build the result_payload dict for a tool span."""
        return payloads.build_tool_result(span_data)

    def _build_agent_params(self, span_data: Any) -> dict[str, Any]:
        """Build the payload (params) dict for an agent span."""
        return payloads.build_agent_params(span_data)

    def _build_agent_result(self, span_data: Any) -> dict[str, Any]:
        """Build the result_payload dict for an agent span."""
        return payloads.build_agent_result(span_data)

    def set_parent_span(self, span_id: str | None) -> None:
        """Set the parent span ID for the next agent invocation (sync path only).

        Only needed when using ``agent.invoke()`` via ``run_in_executor``.
        In that case, ``before_agent`` runs in a worker thread where
        ``contextvars`` are not inherited, so the parent span ID must be
        passed explicitly before entering the executor.

        When using ``agent.ainvoke()`` (the recommended async path), parent
        wiring is automatic via ``SpanContextStack`` — do not call this method.

        Args:
            span_id: The span ID to use as the parent, or None to clear it.
        """
        self._current_parent_span_id = span_id

    def _create_agent_span_sync(
        self,
        instance: AgentInstanceHandle,
        params: dict[str, Any],
    ) -> str:
        """Synchronously create an agent span and return its ID.

        Uses run_coroutine_threadsafe to block until the span is created,
        ensuring the ID is available for child spans to reference.
        """
        loop = self._loop
        if loop is None or loop.is_closed():
            return ""

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None and running_loop is loop:
            raise RuntimeError(
                "_create_agent_span_sync must be called from a non-event-loop thread"
            )

        # Use whatever parent was set by set_parent_span() from the async side.
        # We cannot read the SpanContextStack here because run_in_executor does
        # not copy contextvars into threads (only asyncio.Task does).
        parent_span_id = self._current_parent_span_id

        future = asyncio.run_coroutine_threadsafe(
            instance.create_span(
                schema_name="langchain:agent",
                payload=params,
                parent_span_id=parent_span_id,
            ),
            loop,
        )
        span_id = future.result(timeout=5.0)
        self._agent_span_id = span_id
        self._current_parent_span_id = span_id
        return span_id

    def _emit_child_span(self, span_data: Any, schema_name: str | None = None) -> None:
        """Schedule a child span (LLM/tool) emission with parent tracking.

        Uses the current parent span ID from _current_parent_span_id.
        """
        if self._instance is None:
            return
        loop = getattr(self, "_loop", None)
        if loop is None or loop.is_closed():
            return

        instance = self._instance
        schema_name = schema_name or span_data.type
        parent_span_id = self._current_parent_span_id
        pending = self._pending_emit_futures

        if schema_name == "langchain:llm":
            params = self._build_llm_params(span_data)
            result = self._build_llm_result(span_data)
        elif schema_name.startswith("langchain:tool"):
            params = self._build_tool_params(span_data, schema_name)
            result = self._build_tool_result(span_data)
        else:
            return

        is_failed = span_data.status == "failed"

        async def _emit() -> None:
            async with instance.span(schema_name, parent_span_id=parent_span_id) as ctx:
                await ctx.start(params)
                if is_failed:
                    await ctx.fail(result)
                else:
                    await ctx.complete(result)

        def _on_emit_done(task: asyncio.Task[None]) -> None:
            try:
                pending.remove(task)
            except ValueError:
                pass

            if task.cancelled():
                return

            error = task.exception()
            if error is not None:
                self._pending_emit_error = self._prefer_shutdown_error(
                    self._pending_emit_error,
                    cast(Exception, error),
                )

        def _schedule() -> None:
            task = loop.create_task(_emit())
            pending.append(task)
            task.add_done_callback(_on_emit_done)

        loop.call_soon_threadsafe(_schedule)

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Hook called before agent starts execution.

        Creates a root span for the entire agent execution.

        Args:
            state: The agent state.
            runtime: The runtime context.

        Returns:
            Optional state updates.
        """
        try:
            self._throw_if_terminated()
            if self._instance is None:
                return None

            messages = []
            if hasattr(state, "get"):
                messages = state.get("messages", [])
            elif hasattr(state, "messages"):
                messages = state.messages

            params = self._build_agent_params(
                AgentSpan(
                    name="agent",
                    type="langchain:agent",
                    inputs={
                        "messages": [str(m) for m in messages[-3:]] if messages else []
                    },
                )
            )
            self._create_agent_span_sync(self._instance, params)
            logger.debug("Created agent span %s", self._agent_span_id)
            return None

        except Exception as e:
            _raise_if_telemetry_failure(e)
            if isinstance(e, PrefactorTerminatedError):
                raise
            logger.error("Error in before_agent: %s", e, exc_info=True)
            return None

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Hook called after agent completes execution.

        Finishes the agent span created in before_agent.

        Args:
            state: The agent state.
            runtime: The runtime context.

        Returns:
            Optional state updates.
        """
        try:
            if self._agent_span_id is None or self._instance is None:
                return None

            messages = []
            if hasattr(state, "get"):
                messages = state.get("messages", [])
            elif hasattr(state, "messages"):
                messages = state.messages

            outputs = {"messages": [str(m) for m in messages[-3:]] if messages else []}
            result = {"outputs": outputs}

            loop = self._loop
            if loop is None or loop.is_closed():
                return None

            import asyncio

            instance = self._instance
            span_id = self._agent_span_id

            async def _finish() -> None:
                await instance.finish_span(span_id, result_payload=result)

            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            if running_loop is not None and running_loop is loop:
                raise RuntimeError(
                    "after_agent must be called from a non-event-loop thread; "
                    "use aafter_agent for async execution"
                )

            future = asyncio.run_coroutine_threadsafe(_finish(), loop)
            future.result(timeout=5.0)

            self._agent_span_id = None
            self._current_parent_span_id = None
            logger.debug("Finished agent span %s", span_id)

        except Exception as e:
            _raise_if_telemetry_failure(e)
            logger.error("Error in after_agent: %s", e, exc_info=True)

        return None

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Async hook called before agent starts execution.

        Creates a ``langchain:agent`` span using the async context manager so
        that ``SpanContextStack`` is updated automatically.  Any outer workflow
        span already on the stack (e.g. ``workflow:agent_step``) is picked up
        as the parent without any manual ``set_parent_span()`` call.

        The span context is kept open and stored in ``_agent_span_context``
        until ``aafter_agent`` exits it.

        Args:
            state: The agent state.
            runtime: The runtime context.

        Returns:
            Optional state updates.
        """
        try:
            self._throw_if_terminated()
            instance = await self._instance_for_tracing()
            if instance is None:
                return None

            messages = []
            if hasattr(state, "get"):
                messages = state.get("messages", [])
            elif hasattr(state, "messages"):
                messages = state.messages

            params = self._build_agent_params(
                AgentSpan(
                    name="agent",
                    type="langchain:agent",
                    inputs={
                        "messages": [str(m) for m in messages[-3:]] if messages else []
                    },
                )
            )

            # Enter the span context manager and store both the CM object (for
            # __aexit__ in aafter_agent) and the yielded SpanContext.
            # SpanContextStack.peek() here returns the outer workflow span
            # because we are executing in the async event loop context.
            self._agent_span_cm = instance.span("langchain:agent")
            try:
                self._agent_span_context = await self._agent_span_cm.__aenter__()
                await self._agent_span_context.start(params)
            except BaseException:
                import sys

                await self._agent_span_cm.__aexit__(*sys.exc_info())
                self._agent_span_cm = None
                self._agent_span_context = None
                raise

            self._agent_span_id = self._agent_span_context.id
            logger.debug("Created agent span %s (async)", self._agent_span_id)

        except Exception as e:
            _raise_if_telemetry_failure(e)
            if isinstance(e, PrefactorTerminatedError):
                raise
            logger.error("Error in abefore_agent: %s", e, exc_info=True)

        return None

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Async hook called after agent completes execution.

        Finishes the ``langchain:agent`` span opened by ``abefore_agent`` by
        exiting its async context manager.

        Args:
            state: The agent state.
            runtime: The runtime context.

        Returns:
            Optional state updates.
        """
        try:
            if self._agent_span_cm is None or self._agent_span_context is None:
                return None

            messages = []
            if hasattr(state, "get"):
                messages = state.get("messages", [])
            elif hasattr(state, "messages"):
                messages = state.messages

            outputs = {"messages": [str(m) for m in messages[-3:]] if messages else []}
            await self._agent_span_context.complete({"outputs": outputs})
            await self._agent_span_cm.__aexit__(None, None, None)

            logger.debug("Finished agent span %s (async)", self._agent_span_id)
            self._agent_span_cm = None
            self._agent_span_context = None
            self._agent_span_id = None

        except Exception as e:
            _raise_if_telemetry_failure(e)
            logger.error("Error in aafter_agent: %s", e, exc_info=True)

        return None

    # Model call wrapping

    def wrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        """Wrap synchronous model calls to trace LLM execution.

        Args:
            request: The model request.
            handler: The function that executes the model call.

        Returns:
            The model response.
        """
        self._throw_if_terminated()
        inputs = self._extract_model_inputs(request)
        span_data = LLMSpan(
            name=self._get_name_from_request(request),
            type="langchain:llm",
            inputs=inputs,
            model_name=inputs.get("model"),
        )

        try:
            response = handler(request)

            span_data.complete(outputs=self._extract_model_outputs(response))
            span_data.token_usage = extract_token_usage(response)

            self._emit_child_span(span_data)
            logger.debug("Model call completed")
            return response

        except Exception as e:
            span_data.fail(e)
            self._emit_child_span(span_data)
            logger.error("Model call failed: %s", e, exc_info=True)
            raise

    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        """Wrap async model calls to trace LLM execution.

        Args:
            request: The model request.
            handler: The function that executes the model call.

        Returns:
            The model response.
        """
        self._throw_if_terminated()
        instance = await self._instance_for_tracing()
        if instance is None:
            return await handler(request)

        inputs = self._extract_model_inputs(request)
        span_data = LLMSpan(
            name=self._get_name_from_request(request),
            type="langchain:llm",
            inputs=inputs,
            model_name=inputs.get("model"),
        )

        async with instance.span("langchain:llm") as ctx:
            await ctx.start(self._build_llm_params(span_data))
            try:
                response = await handler(request)

                span_data.complete(outputs=self._extract_model_outputs(response))
                span_data.token_usage = extract_token_usage(response)

                await ctx.complete(self._build_llm_result(span_data))
                logger.debug("Model call completed")
                return response

            except Exception as e:
                span_data.fail(e)
                await ctx.fail(self._build_llm_result(span_data))
                logger.error("Model call failed: %s", e, exc_info=True)
                raise

    # Tool call wrapping

    def wrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        """Wrap synchronous tool calls to trace tool execution.

        Args:
            request: The tool request.
            handler: The function that executes the tool call.

        Returns:
            The tool response.
        """
        self._throw_if_terminated()
        inputs = self._extract_tool_inputs(request)
        tool_name = inputs.get("tool_name", "unknown_tool")

        span_data = ToolSpan(
            name=tool_name,
            type="langchain:tool",
            inputs=inputs,
            tool_name=tool_name,
            arguments=inputs.get("arguments", {}),
        )
        schema_name = self._resolve_tool_schema_name(tool_name)

        try:
            response = handler(request)

            outputs = self._extract_tool_output(response)
            span_data.complete(outputs=outputs)

            self._emit_child_span(span_data, schema_name=schema_name)
            logger.debug("Tool call completed (%s)", tool_name)
            return response

        except Exception as e:
            span_data.fail(e)
            self._emit_child_span(span_data, schema_name=schema_name)
            logger.error("Tool call failed: %s", e, exc_info=True)
            raise

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        """Wrap async tool calls to trace tool execution.

        Args:
            request: The tool request.
            handler: The function that executes the tool call.

        Returns:
            The tool response.
        """
        self._throw_if_terminated()
        instance = await self._instance_for_tracing()
        if instance is None:
            return await handler(request)

        inputs = self._extract_tool_inputs(request)
        tool_name = inputs.get("tool_name", "unknown_tool")

        span_data = ToolSpan(
            name=tool_name,
            type="langchain:tool",
            inputs=inputs,
            tool_name=tool_name,
            arguments=inputs.get("arguments", {}),
        )
        schema_name = self._resolve_tool_schema_name(tool_name)

        async with instance.span(schema_name) as ctx:
            await ctx.start(self._build_tool_params(span_data, schema_name))
            try:
                response = await handler(request)

                span_data.complete(outputs=self._extract_tool_output(response))

                await ctx.complete(self._build_tool_result(span_data))
                logger.debug("Tool call completed (%s)", tool_name)
                return response

            except Exception as e:
                span_data.fail(e)
                await ctx.fail(self._build_tool_result(span_data))
                logger.error("Tool call failed: %s", e, exc_info=True)
                raise

    def _resolve_tool_schema_name(self, tool_name: str) -> str:
        """Resolve a tool's configured span type, if one exists."""
        return self._tool_span_types.get(tool_name, "langchain:tool")
