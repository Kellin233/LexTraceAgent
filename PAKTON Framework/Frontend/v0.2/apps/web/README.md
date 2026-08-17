# Open Canvas reference inside PAKTON

This directory is an upstream Open Canvas-derived UI reference. It is **not** the PAKTON backend documentation.

> **PAKTON runtime boundary:** PAKTON does not use the Open Canvas LangGraph server, `langgraph dev`, `LANGGRAPH_API_URL`, Open Canvas thread database, or the upstream agent server described in older sections of this file. The current backend is the PAKTON FastAPI API plus Celery worker, PostgreSQL, RabbitMQ, and Redis.

## Run the PAKTON client

Start the backend services first:

1. PAKTON API on `http://localhost:5001` (or a configured reverse-proxy URL)
2. Celery worker
3. PostgreSQL, RabbitMQ, and Redis
4. Then start this Next.js app

From this directory:

```bash
yarn install
cp .env.example .env
yarn dev
```

The app listens on `http://localhost:3000` by default. Set the compatibility-named API variable to the PAKTON API:

```text
NEXT_PUBLIC_ARCHIVIST_API_URL=http://localhost:5001
```

Despite its historical name, `NEXT_PUBLIC_ARCHIVIST_API_URL` is the base URL used by the frontend for PAKTON API requests.

## PAKTON requests made by this UI

The current integration creates a session, uploads a document, polls its Celery task, and streams query steps:

```text
POST /sessions
POST /index/document/
GET  /task_status/{task_id}
POST /query/stream_steps/sse
```

The stream request includes `query` and the required `session_id`, plus `thread_id` when continuing a conversation. The worker emits SSE events such as `step`, `complete`, and `error`. Conversation history uses the API's `/conversations` routes when enabled.

The API validates that the session exists and that it contains ready documents before running a document-scoped query. See [`PAKTON Framework/API/README.md`](../../../../API/README.md) and [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../../../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).

## Upstream Open Canvas material

The source tree and dependencies retain upstream Open Canvas names and optional integrations for UI compatibility. References to LangGraph CLI/server installation, `LANGGRAPH_API_URL`, thread-database troubleshooting, Web search, or alternate model providers describe the upstream project or historical compatibility code only. They are not steps required to run the current PAKTON API path.
