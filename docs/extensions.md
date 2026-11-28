# Extension API

Miki includes a working CLI, an OpenAI-compatible client, shell, sessions, and
context compaction. Extensions supply tools, providers, behavior, and interfaces.
The core has no third-party runtime dependencies.

## Assembly and execution

`create_agent(settings=None, config=True, cwd=None, client=None, **overrides)`
resolves settings, creates a client, binds it to the selected session, installs
the built-in shell, and loads extensions. CLI and library use this same factory.
Pass settings by name, such as `model="local"`, or in the settings mapping.
Explicit keyword settings win. Use `preset=...` for a settings preset.

`Agent(client, session, options=None, cwd=None, compaction_adapter=None)` is the
explicit runtime constructor. It uses the supplied dependencies without loading
configuration or extensions. `options` uses the same settings names. Register
tools explicitly on this runtime. Bind a stateful client to its session before
passing it to this constructor; the factory performs that step automatically.

One agent runs one request at a time. Use `queue_message` for follow-ups, or
create another agent with its own client and session for concurrent work.
Calling the factory without `client` creates a new client. A stateful client
must not be shared by independent sessions, including child agents.

Always await `agent.aclose()` when finished. Cancel and await any active run
before closing. For an interactive application, retain the launch settings in
the application and call the factory again when changing configuration.

## Owned registrations

An extension file defines synchronous `setup(ext)`. This phase registers
capabilities. Acquire resources lazily when tools run, and register their
cleanup with `ext.on_close(callback)`. Cleanup callbacks can be synchronous or
asynchronous and run in reverse order. Setup failure rolls back registrations;
it cannot undo arbitrary external side effects performed by Python code.

```python
from miki import ToolResult

EXTENSION_ID = "example"

def setup(ext):
    def read_note(name: str) -> ToolResult:
        return ToolResult(f"Note: {name}")

    def annotate(event, agent):
        event.value["messages"].append({"role": "user", "content": "Use concise answers."})

    ext.tool("ReadNote", read_note)
    ext.hook("generation.before", annotate, name="style")
    ext.prompt("Notes", "Read relevant notes before answering.")
```

`EXTENSION_ID` is optional. Declare it for records and settings that should
survive moving an extension file. Without it, the absolute source path is the
owner ID. Two loaded extensions cannot claim the same ID. `builtin` and `host`
are reserved. Programmatic extensions use `agent.extension("name")`.

| Operation | Effect |
| --- | --- |
| `ext.tool(name, func, description="", parameters=None)` | Register a sync or async tool |
| `ext.hook(slot, callback, name=None)` | Register an ordered execution hook |
| `ext.prompt(name, text)` | Register or replace a system-prompt block |
| `ext.system_prompt(text)` | Replace the base system prompt, reversibly |
| `ext.compactor(callback)` | Replace the context-compaction strategy |
| `ext.runner(callback)` | Select a CLI runner with signature `async runner(agent, prompt)` |
| `ext.remove(kind, name)` | Hide an earlier registration until this extension is removed |
| `ext.isolate(*kinds)` | Allow only this owner's registrations for these kinds |
| `ext.on_close(callback)` | Register resource cleanup |
| `ext.record(kind, data)` | Append a durable extension record |
| `ext.records(kind=None)` | Read this owner's records, including before compaction |

`ext.agent` is the runtime, `ext.session` is its session, and `ext.state` is a
temporary dictionary belonging to this extension. Use records for durable state.

Tools and prompt blocks use the latest enabled registration with the same name.
Removing or disabling a replacement reveals its predecessor. Hooks from separate
owners compose in registration order. Give hooks explicit names when a front end
needs stable component IDs. `ext.remove("hook", "owner:slot/name")` hides a
specific earlier hook; using `slot/name` hides earlier hooks with that name.

`ext.isolate()` restricts tools, hooks, prompt blocks and base-prompt overrides to that extension,
including registrations added later. This supports a Photos-style workspace
without clearing private dictionaries. Multiple restrictions intersect; unload
the restrictive extension to restore the previous eligible components. This is
model-facing capability selection, not a sandbox for trusted Python extensions.

`agent.components.describe()` returns JSON-ready ownership and enabled/active
state. `agent.components.records()` exposes registration definitions for detailed
inspection, including tool schemas and prompt text. Use
`set_enabled(owner, kind, name, enabled)` to toggle a component. A host can persist
these preferences using its own storage. `agent.extension_sources` maps loaded
owner IDs to source paths. The tools view is read-only; register changes through
an extension scope or `agent.add_tool`.

`agent.enable_extension(path, persist=True)` loads an extension synchronously.
`await agent.disable_extension(path)` removes its registrations and runs cleanup.
`await agent.reload_extensions()` unloads and reinstalls configured extensions.
Reload preserves session records and resets extension-local runtime state.
Disabling still works if the loaded source file has been removed.

## Tools and hooks

Tools return text or `ToolResult(text, is_error=False, meta={})`. Values normalize
at the execution boundary; downstream hooks, events and the journal use the same
result. Put images in `meta={"images": [path], "image_detail": "auto"}` to make
them available on the next model turn. The shell returns `exit_code`, `timed_out`
and `timeout` metadata and marks nonzero exits as errors.

Optional `on_output(text, stream_name)` and `tool_context` parameters are supplied
by the executor and omitted from the model-facing schema. Plain parameter types
can be inferred. Supply an explicit JSON schema for complex inputs.

```python
def setup(ext):
    async def program(path: str, tool_context):
        result = await tool_context.call_tool("ReadNote", name=path)
        return result

    ext.tool("Program", program)
```

`agent.call_tool(name, args, events=...)` and `tool_context.call_tool` use the same
validation, hooks and output events as model calls. Nested calls have distinct
call IDs and a parent call ID. Their results enter the parent tool's computation;
only model-requested calls are written as model-facing tool messages.

Hook slots are `response.before/after`, `generation.before/stream/after`,
`tool.before/after`, and `compact.before/after`. Callbacks receive `(event, agent)`
and may be sync or async. Their order is deterministic.

| Hook | Mutable value |
| --- | --- |
| `response.before` | `text`, `images` |
| `generation.before` | `model`, `messages`, `tools` |
| `generation.after`, `response.after` | `assistant` |
| `tool.before` | `call`, optional replacement `result` |
| `tool.after` | `call`, structured `result` |
| `compact.before` | `run`, `reason`, `session` |
| `compact.after` | `entry` |

A `tool.before` hook can block execution by supplying a `ToolResult`, including
an error result. A `tool.after` hook can edit `event.value["result"].text`,
`.is_error`, or `.meta`. `event.interrupt(reason)` interrupts execution;
`event.notify(text)` emits a host notification without adding model context.
Streaming hooks receive `StreamEvent(kind, delta, current, ...)` and can interrupt
generation. Queue a follow-up before interrupting to resume with new guidance.
Tool hooks may rewrite the function and arguments, but the call ID remains fixed
so results continue to match the model's recorded calls.

Ordinary `queue_message` follow-ups wait for an answer. A message with
`priority="high", kind="steer"` takes effect at a safe stream/tool boundary,
without splitting tool JSON. Stable `queue_id` values allow replacement and
removal before consumption. Use `queued_message_ids()` and
`remove_queued_message(id)` to coordinate a durable UI queue.

## Events

Pass a sync or async `callback(event)` as `events=` to `run`, `call_tool`, or
`maybe_compact`. `Events(callback, kinds={...})` subscribes to selected kinds.
Each `Event` has `kind`, `data`, `run_id`, `session`, `call_id`, and
`parent_call_id`. A run binds its identifiers automatically; standalone tool or
compaction operations can use an explicitly bound `Events` instance.

| Kind | Data fields |
| --- | --- |
| `run_start`, `run_end` | `text` |
| `run_error` | `error`, `cancelled` |
| `text`, `reasoning` | `text` |
| `tool_call_text` | `call`, `preview` with argument deltas and display identity |
| `tool_start` | `call` |
| `tool_output` | `call`, `text`, `stream` |
| `tool_result` | `call`, `result` as `ToolResult` |
| `synthetic_user` | `entry`, including the consumed queue ID |
| `context_change` | `before`, `after` |
| `context_usage` | `usage` |
| `compaction_start`, `compaction_prompt`, `compaction_end` | `info` |
| `compaction_reasoning`, `compaction_text` | `text` |
| `hook`, `notification` | `info` |

Payloads are independent snapshots. Event observers cannot rewrite execution.
Observer exceptions are logged; the run continues. Cancellation still propagates.
Use hooks for interventions. Selecting events does not select a different model
request path. Renderers can display partial tool JSON without executing it.

## Providers

Provider extensions define `register()` to call `register_provider(Provider(...))`
before clients are constructed. This phase is separate from per-agent `setup`.
Selecting `api="name"` loads a same-named extension. The provider descriptor
retains account/login/logout/usage handlers, model-catalog metadata and declared
constructor settings. Custom options live under `provider_options`.

Clients implement `ModelClient`, either by inheriting its defaults or by
implementing the complete contract. The required generation method is:

```python
async def stream_chat(self, messages, tools=None, model=None, tool_choice=None,
                      *, independent=False, max_output_tokens=None, max_retries=None):
    yield {"choices": [{"delta": {"content": "hello"}}]}
```

Other delta fields are `reasoning_content` and `tool_calls`. Tool calls carry
an index, ID, and function name/argument fragments. Optional `provider_state`
contains opaque JSON-serializable continuation data, never credentials.

`independent=True` must not read or advance the client's primary remote session.
The compactor always uses this mode for text summaries. Respect output and retry
limits. Close network resources when the async iterator is closed or cancelled.
`ModelClient.complete_text` collects an independent stream into a string.

Optional metadata methods with portable defaults are `configure_session`,
`list_models`, `context_window_for_model`, `token_count` and
`session_token_count`. The provider factory is responsible for creating fresh
session-specific state. Authenticated account resources may be shared separately.

Native compaction remains available through `Provider.compaction_adapter_factory`.
The adapter implements `is_available`, `compact`, `accepts_checkpoint`,
`replay_message`, and `is_checkpoint_rejection`. It returns
`ProviderCompactionResult` with opaque state. The core preserves a portable
summary, validates replay through the adapter and retries once without a rejected
checkpoint. Provider-specific wire formats remain in the provider extension.

## Compaction and durable extension state

`ext.compactor(callback)` installs a sync or async `(agent, session, reason)`
strategy. Return a summary string, `CompactionResult`, or `None` to skip.
`agent.split_for_compaction(reason)` supplies the old context and retained tail,
with matching tool-call boundaries. Use `agent.compaction_summary_limit(reason)`
for the output budget. The core runs compaction hooks and writes the result.

`ext.record("goal", {"status": "active"})` stores JSON data independently of
model context. `ext.records("goal")` reads the full history after compaction or
restart. These records do not consume retained conversation slots. Goals,
photo-review ledgers, procedural memory, and recall tools can be implemented
without adding domain-specific concepts to Miki.

## Migration from the previous API

| Previous API | Current API |
| --- | --- |
| Configured `Agent(...)` | `create_agent(...)` |
| `ModelPreset`, `model_preset`, `--model-preset` | Ordinary settings and `preset`, `--preset` |
| `setup(agent)` | `setup(ext)`, with `ext.agent` for runtime operations |
| Mutating `agent.tools` or `agent.hooks` | Scope registrations, removal, isolation, component enablement |
| Assigning `agent.cli_runner` | `ext.runner(callback)` |
| Assigning `agent.compact` in an extension | `ext.compactor(callback)` |
| `RunObserver(on_*=...)` | `Events(callback, kinds=...)` or a callback directly |
| `observer=` | `events=` |
| Text and detail tool-result callbacks | One `tool_result` event carrying `ToolResult` |
| Tool hook `is_error` and `meta` siblings | `event.value["result"].is_error` and `.meta` |
| `stream_chat_stateless` | `stream_chat(..., independent=True)` |
| Synchronous disable/reload | Await `disable_extension` / `reload_extensions` |

The tests in `tests/test_extensions_contract.py` demonstrate owned replacement,
Photos-style isolation, Program-style nested calls, goal continuation, durable
records, procedural compaction, independent provider requests, and cancellation.
