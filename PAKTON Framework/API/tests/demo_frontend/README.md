# PAKTON API chat demo (test-only)

This small React client is a **test/demo frontend** for the PAKTON API `POST /query/sse` route. It is not the current v0.2 production frontend and it does not use a LangGraph server.

## Prerequisites

- Node.js and npm/yarn
- A local PAKTON API at `http://localhost:5001`
- Celery worker, PostgreSQL, RabbitMQ, and Redis running
- API authentication disabled for this demo, or code changes to send a valid bearer token
- A valid `session_id` containing at least one ready document

## Install and start

```bash
cd "PAKTON Framework/API/tests/demo_frontend"
npm install
./start.sh
```

The demo listens on `http://localhost:3012` by default.

## Request contract

The demo sends JSON to `/query/sse`. A current request must include `session_id`:

```json
{
  "query": "What restrictions apply to disclosure?",
  "session_id": "session-...",
  "thread_id": null,
  "config": {}
}
```

Create a session with `POST /sessions` and index a document before using this demo. Save the returned `thread_id` from the SSE response to continue a conversation. The API emits `chunk`, `complete`, and `error` events.

## Boundary

The demo is retained for endpoint troubleshooting and regression checks. For the current Next.js client and its actual production flow (`/sessions` → `/index/document/` → `/task_status/{task_id}` → `/query/stream_steps/sse`), see [`PAKTON Framework/Frontend/v0.2/README.md`](../../../Frontend/v0.2/README.md).
