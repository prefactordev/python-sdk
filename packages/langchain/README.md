# prefactor-langchain

LangChain integration for Prefactor observability. This package provides automatic tracing for LangChain agents using LangChain-specific span types.

## Installation

```bash
pip install prefactor-langchain
```

## Usage

### Factory pattern (quickest setup)

```python
from prefactor_langchain import LangChainToolSchemaConfig, PrefactorMiddleware

middleware = PrefactorMiddleware.from_config(
    api_url="https://app.prefactorai.com",
    api_token="your-api-token",
    agent_id="my-agent",  # Optional for deployment-scoped tokens
    agent_name="My Agent",  # optional
    tool_schemas={
        "send_email": LangChainToolSchemaConfig(
            span_type="send-email",
            input_schema={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "format": "email"},
                    "subject": {"type": "string"},
                },
                "required": ["to", "subject"],
            },
        )
    },
)

# Use with LangChain's create_agent()
# Your agent will automatically create spans for:
# - Agent execution (langchain:agent)
# - LLM calls (langchain:llm)
# - Tool executions (langchain:tool)
# - Tool-specific executions (for example langchain:tool:send-email)

result = agent.invoke({"messages": [...]})

# Middleware owns both client and instance; close when done
await middleware.close()
```

With a deployment-scoped token you can omit `agent_id`; the backend derives the
agent and environment from the token during registration.

### Pre-configured client

Pass a client you created yourself when you need full control over its
configuration or when you want to share a client across multiple middlewares.

```python
from prefactor_core import PrefactorCoreClient, PrefactorCoreConfig
from prefactor_http.config import HttpClientConfig
from prefactor_langchain import PrefactorMiddleware

http_config = HttpClientConfig(
    api_url="https://app.prefactorai.com", api_token="your-api-token"
)
config = PrefactorCoreConfig(http_config=http_config)
client = PrefactorCoreClient(config)
await client.initialize()

middleware = PrefactorMiddleware(
    client=client,
    agent_id="my-agent",  # Optional for deployment-scoped tokens
    agent_name="My Agent",
)

result = agent.invoke({"messages": [...]})

# You own the client; close both separately
await middleware.close()  # closes the agent instance only
await client.close()
```

### Stored prompts and tool descriptions

To run an agent with the prompt stored in Prefactor, create the middleware
with `execution_mode="prompt_managed"`. Each run then registers as
`prompt_managed` and must use the prompt version Prefactor gives it. The
default, `"remote"`, is for agents whose prompt is in their own code, and
those runs don't get a prompt version. The middleware sends this setting as
`agent_version.execution_mode` every time it registers a run.

Call `agent_prompt()` at the start of the run, before the agent's first model
call. It registers the run, and the middleware then traces the agent under
that run.

```python
middleware = PrefactorMiddleware.from_config(
    api_url="https://app.prefactorai.com",
    api_token="your-api-token",
    agent_id="my-agent",
    execution_mode="prompt_managed",
)

prompt = await middleware.agent_prompt()

agent = create_agent(
    model="openai:gpt-4o",
    tools=prompt.tools([lookup_order, send_email]),
    system_prompt=prompt.system_prompt or SYSTEM_PROMPT,
    middleware=[middleware],
)
result = await agent.ainvoke({"messages": [...]})

# End the run. The next agent_prompt() call registers a new one.
await middleware.close()
```

- `prompt.system_prompt` and `prompt.user_message` are the stored values as
  they are. Either may be `None`, and both are when the run isn't
  `prompt_managed`, so give your own value for that case.
- `prompt.tools(tools)` returns copies of LangChain tools with the stored tool
  descriptions and top-level parameter descriptions applied, matched by name.
  Each tool keeps its own args schema and validation. Tools and parameters
  without a stored description keep the description in code. When the run
  isn't `prompt_managed`, it returns `tools` as they are.
  `apply_tool_descriptions(tools, prompt.tool_descriptions)` does the same.
- `prompt.prompt_version` says which prompt version is in use, or is `None`
  when the run isn't `prompt_managed`.

If `agent_prompt()` can't load the prompt from Prefactor, it raises
`AgentPromptLoadError` (from `prefactor_core`), with the underlying error, such
as a network, timeout, authentication or server error, as its `cause`. If the
run is `prompt_managed` but the environment has no prompt version, it raises
`AgentPromptVersionMissingError`, which is a subclass of
`AgentPromptLoadError`. The SDK has no built-in fallback prompt.

`close()` ends the current run. You can reuse the middleware: call
`agent_prompt()` again at the start of the next run and it registers a new
run. A middleware from `from_config()` opens a new client for it. With a
middleware you created from an `instance`, `close()` doesn't finish that
instance, and `agent_prompt()` keeps returning its prompt.

We recommend that if `agent_prompt()` raises, you don't run the agent, because
it doesn't have its current prompt. If you choose to run it anyway, catch
`AgentPromptLoadError` and use your own prompt. The run won't be recorded:
the middleware calls the model and tools as usual but doesn't trace them or
register a run. The next run is recorded again after you call `close()` or
`agent_prompt()`.

```python
from prefactor_core import AgentPromptLoadError

try:
    prompt = await middleware.agent_prompt()
    system_prompt = prompt.system_prompt or SYSTEM_PROMPT
    tools = prompt.tools(tools)
except AgentPromptLoadError:
    logger.exception("Running without the stored prompt")
    system_prompt = SYSTEM_PROMPT
```

### SchemaRegistry composition

Use a shared ``SchemaRegistry`` when you want custom workflow span types and
LangChain tool schemas to be published together.

```python
from prefactor_core import SchemaRegistry
from prefactor_langchain import (
    LangChainToolSchemaConfig,
    PrefactorMiddleware,
    register_langchain_schemas,
)

registry = SchemaRegistry()
registry.register_type(
    name="workflow:run",
    params_schema={"type": "object"},
    result_schema={"type": "object"},
)
register_langchain_schemas(
    registry,
    tool_schemas={
        "send_email": LangChainToolSchemaConfig(
            span_type="send-email",
            input_schema={
                "type": "object",
                "properties": {"to": {"type": "string"}},
                "required": ["to"],
            },
        )
    },
)

middleware = PrefactorMiddleware.from_config(
    api_url="https://app.prefactorai.com",
    api_token="your-api-token",
    agent_id="my-agent",  # Optional for deployment-scoped tokens
    schema_registry=registry,
)
```

### Pre-configured instance (spans outside the agent)

Pass an `AgentInstanceHandle` you created yourself when you also need to
instrument code that lives **outside** the LangChain agent — for example,
pre-processing steps, post-processing, or any custom business logic that
should appear as siblings of the agent spans in the same trace.

```python
from prefactor_core import PrefactorCoreClient, PrefactorCoreConfig
from prefactor_http.config import HttpClientConfig
from prefactor_langchain import PrefactorMiddleware

http_config = HttpClientConfig(
    api_url="https://app.prefactorai.com", api_token="your-api-token"
)
config = PrefactorCoreConfig(http_config=http_config)
client = PrefactorCoreClient(config)
await client.initialize()

instance = await client.create_agent_instance(agent_id="my-agent")
await instance.start()

# Share the instance with the middleware
middleware = PrefactorMiddleware(instance=instance)

# Instrument your own code using the same instance
async with instance.span("custom:preprocessing") as ctx:
    ctx.set_payload({"step": "preprocess", "status": "ok"})

# Run your agent — the middleware traces it automatically under the same instance
result = agent.invoke({"messages": [...]})

async with instance.span("custom:postprocessing") as ctx:
    ctx.set_payload({"step": "postprocess", "result": str(result)})

# You own the instance and client; clean them up yourself
await instance.finish()
await client.close()
```

If you pass ``tool_schemas=...`` with a pre-created instance, the middleware
uses those mappings to emit the right tool span types at runtime. The instance's
already-registered schema version is not mutated, so you must register matching
tool schemas before creating the instance if you want those per-tool span types
to appear in the backend schema version.

### LangGraph graphs

The middleware only sees agents built with `create_agent`. To trace a custom LangGraph `StateGraph`, pass `PrefactorCallbackHandler` in the run config instead. The handler records a `langchain:agent` span for the graph run, a `langchain:node` span for each node, and `langchain:llm` and `langchain:tool` spans for the model and tool calls inside each node. Model and tool calls made by a `create_agent` subagent inside a node appear under that node.

```python
from prefactor_core import PrefactorCoreConfig, SchemaRegistry
from prefactor_http.config import HttpClientConfig
from prefactor_langchain import PrefactorCallbackHandler, register_langchain_schemas

registry = SchemaRegistry()
tool_span_types = register_langchain_schemas(registry)

config = PrefactorCoreConfig(
    http_config=HttpClientConfig(
        api_url="https://app.prefactorai.com", api_token="your-api-token"
    ),
    schema_registry=registry,
)
client = PrefactorCallbackHandler.create_client(config)
await client.initialize()

instance = await client.create_agent_instance(
    agent_id="my-agent",
    agent_version={"name": "My Graph", "external_identifier": "my-graph-v1"},
)
await instance.start()

handler = PrefactorCallbackHandler(instance=instance, tool_span_types=tool_span_types)
result = await graph.ainvoke(state, config={"callbacks": [handler]})

# You own the instance and client; clean them up yourself
await instance.finish()
await client.close()
```

Do not add `PrefactorMiddleware` to agents that run inside a traced graph; each model and tool call would be recorded twice. Each span is created with an HTTP request before the node, model or tool call continues, which adds a little latency to every step.

## Span Types

This package creates LangChain-specific spans with the `langchain:*` namespace:

- **`langchain:agent`** - Agent executions and LangGraph graph runs
- **`langchain:node`** - LangGraph node executions (callback handler only)
- **`langchain:llm`** - LLM calls with model metadata (name, provider, token usage)
- **`langchain:tool`** - Tool executions including retrievers

Each span payload includes:
- Timing information (start_time, end_time)
- Inputs and outputs
- Error information with stack traces
- LangChain-specific metadata

Trace correlation (span_id, parent_span_id, trace_id) is handled automatically by the prefactor-core client.

## Features

- **Automatic LLM call tracing** - Captures model name, provider, token usage, temperature
- **Tool execution tracing** - Records tool name, arguments, execution time
- **Agent/chain tracing** - Tracks agent lifecycle and message history
- **Token usage capture** - Automatically extracts prompt/completion/total tokens
- **Error tracking** - Captures error type, message, and stack traces
- **Automatic parent-child relationships** - Uses SpanContextStack for hierarchy
- **Bring your own instance** - Share a single `AgentInstanceHandle` between the middleware and your own instrumentation

## Architecture

This package follows the LangChain Adapter Redesign principles:

1. **Package Isolation**: LangChain-specific span types and schemas live in this package
2. **Opaque Payloads**: Span data is sent as payload to prefactor-core
3. **Type Namespacing**: Uses `langchain:agent`, `langchain:llm`, `langchain:tool` prefixes
4. **Uses prefactor-core**: All span/instance management via the prefactor-core client

The middleware:
1. Accepts a `PrefactorCoreClient`, or a pre-created `AgentInstanceHandle`, or creates its own client via `from_config()`
2. Registers or borrows an agent instance
3. Creates spans with LangChain-specific payloads
4. Leverages `SpanContextStack` for automatic parent detection

## Development

Run tests:
```bash
pytest tests/
```

## License

MIT
