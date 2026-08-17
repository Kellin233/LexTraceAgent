# Frontend Integration Guide — PAKTON API and conversation state

This guide documents the current PAKTON API integration. The examples are test/demo examples, not a separate LangGraph or Archivist backend.

> **Current runtime:** the API is FastAPI; long-running evidence and research work runs in Celery. `/query/sse` and `/query/stream_steps/sse` are Orchestrator facade routes. Orchestrator adapts the workflow; it is not a separate conversation server.

## Prerequisites

1. Start the PAKTON API on `http://localhost:5001` (or set the API base URL).
2. Start the Celery worker, PostgreSQL, RabbitMQ, and Redis.
3. Create a session with `POST /sessions`.
4. Upload and finish indexing at least one document in that session before calling document-scoped query routes.
5. If authentication is enabled, include `Authorization: Bearer <supabase-jwt>` on every request.

Every query example below includes the required `session_id`.

## Create a session and index a document

```javascript
const sessionResponse = await fetch(`${API_URL}/sessions`, {
  method: "POST",
  headers: { Authorization: `Bearer ${jwtToken}` },
});
const { data } = await sessionResponse.json();
const sessionId = data.session_id;

const form = new FormData();
form.append("file", file);
form.append(
  "metadata",
  JSON.stringify({ session_id: sessionId, title: file.name }),
);

const indexResponse = await fetch(`${API_URL}/index/document/`, {
  method: "POST",
  headers: { Authorization: `Bearer ${jwtToken}` },
  body: form,
});
const { data: indexData } = await indexResponse.json();
const taskId = indexData.task_id;
```

Poll `GET /task_status/{taskId}` until the task succeeds and the document is ready. The current upload path supports PDF, DOCX, and TXT files.

## Stream a query

`POST /query/sse` returns a final SSE chunk and completion event. `POST /query/stream_steps/sse` additionally emits intermediate workflow steps. Both accept the same request model:

```javascript
const response = await fetch(`${API_URL}/query/stream_steps/sse`, {
  method: "POST",
  headers: {
    Authorization: `Bearer ${jwtToken}`,
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  },
  body: JSON.stringify({
    query: "What restrictions apply to disclosure?",
    session_id: sessionId,
    thread_id: savedThreadId ?? null,
    config: {
      mode: "hybrid",
      max_num_turns: 3,
      loop_enabled: true,
    },
  }),
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";

while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  buffer += decoder.decode(value, { stream: true });
  const lines = buffer.split("\n");
  buffer = lines.pop() ?? "";

  for (const line of lines) {
    if (!line.startsWith("data: ")) continue;
    const event = JSON.parse(line.slice(6));
    if (event.thread_id) savedThreadId = event.thread_id;
    if (event.type === "step") {
      renderStep(event.step);
    } else if (event.type === "chunk") {
      renderAnswer(event.chunk);
    } else if (event.type === "complete") {
      markComplete();
    } else if (event.type === "error") {
      showError(event.error);
    }
  }
}
```

A new query may omit `thread_id` or send `null`. Reuse the returned thread ID to continue the same conversation. The `session_id` must remain the same for the document scope.

## Conversation metadata versus loop state

These are related but distinct API concerns:

- `/conversations`, `/conversations/{thread_id}`, and `/conversations/{thread_id}/messages` expose authenticated conversation metadata and messages.
- The loop-state repository stores the structured ResearchAgent state used to resume a workflow. It is scoped by `thread_id`, `session_id`, and owner, with revision checks.
- `ResearchJob` stores the frozen document IDs, request configuration, task status, retrieval snapshot, and final result for an asynchronous operation.

Do not treat a conversation metadata row as proof that a document is ready, and do not use a thread ID without its session ID when resuming a document-scoped query.

## Asynchronous EvidenceAgent and ResearchAgent routes

Use these routes when the client needs a task ID instead of SSE:

```text
POST /evidence/
  body: query, session_id, instructions?, agent_config?, search_config?

POST /evidence/direct/
  body: query, session_id, instructions?, return_chunks?, max_chars?, response_mode?

POST /research/
  body: userQuery, session_id, userContext?, userInstructions?,
        thread_id?, max_num_turns?, search_config?, agent_config?

GET /task_status/{task_id}
```

`search_config.mode` is `vector`, `bm25`, or `hybrid`; `response_mode` is `legal_rag` or `contractnli_classification`. `/evidence/direct/` intentionally bypasses retrieval and supplies persisted full-document context. `/research/` uses an EvidenceAgent callback once per ResearchAgent question and accepts one through five turns (the development default is three).

## Legacy Celery query route

`POST /query/celery` remains for compatibility. It requires `query` and `session_id`; `loop_enabled=false` dispatches the legacy single-pass task, while the loop-enabled path dispatches the ResearchJob-backed ResearchAgent workflow. Prefer `/query/stream_steps/sse` for the current v0.2 frontend.

## Error handling

The API returns an envelope with `message`, `statusCode`, and `data`. Common document-scoped errors are:

- `400`: missing/unknown `session_id`, no ready documents, invalid retrieval mode, or invalid request configuration;
- `401`: authentication required or token invalid;
- `404`: task, conversation, or resource not found;
- `500`: server or worker failure.

For the complete endpoint-to-worker map, see [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).
