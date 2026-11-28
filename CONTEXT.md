# Miki

Miki runs model requests, executes tools, and preserves conversations. Extensions add capabilities and behavior to an agent.

## Language

**Run**:
A response to a user request, including tool rounds and queued continuations, until completion or cancellation.

**Session**:
The durable history of a conversation, including records owned by extensions. Several runs can belong to one session.

**Context**:
The selected conversation material supplied to a model. A compacted context does not replace the session history.

**Registration**:
A named contribution made by an extension or the host, such as a tool, hook, prompt block, or compactor. Its owner determines its lifetime.

**Hook**:
An ordered intervention at a defined point in a run that can inspect or change execution.

**Event**:
A notification of activity in a run for an interface or observer. Observing an event does not change the activity it describes.

**Compactor**:
A strategy that replaces older model context with bounded memory while retaining the original session records.
