# PAKTON Frontend v0.2

PAKTON Frontend v0.2 is the current Next.js/Open Canvas-derived client. It provides a document upload and contract-questioning interface, but its production backend is the **PAKTON API**—not an Open Canvas or LangGraph server.

> **Upstream boundary:** this repository retains Open Canvas source and dependencies for the UI foundation. The PAKTON runtime path uses the API routes listed below and does not start `langgraph dev`, a LangGraph server, or a thread database supplied by Open Canvas.

## Current client flow

```text
/sessions
  -> /index/document/ (multipart upload with metadata.session_id)
  -> /task_status/{task_id}
  -> /query/stream_steps/sse (query + session_id + optional thread_id)
```

The client also reads conversation metadata/messages from `/conversations` routes. The API and Celery worker own document state, task state, retrieval, and loop state.

## Runtime endpoints used by the client

| Client action | PAKTON API route | Notes |
|---|---|---|
| Create a document/query session | `POST /sessions` | Save `data.session_id`. |
| Upload a contract | `POST /index/document/` | Send `metadata` JSON containing `session_id` and the file. |
| Poll indexing | `GET /task_status/{task_id}` | Wait until the document is ready. |
| Stream a query | `POST /query/stream_steps/sse` | Send `query`, `session_id`, and optional `thread_id`; receive SSE steps. |
| Conversation history | `GET /conversations`, `/conversations/{thread_id}`, `/conversations/{thread_id}/messages` | Available when conversation tracking is enabled. |

The same API also exposes the Celery-backed EvidenceAgent `/evidence/` and `/evidence/direct/` routes, plus the ResearchAgent multi-turn `/research/` route. The frontend's stream-steps path is an Orchestrator facade that selects the configured loop or EvidenceAgent fallback.

## Local setup

### Prerequisites

- Node.js and Yarn
- A running PAKTON API/Celery/PostgreSQL/RabbitMQ/Redis stack; see [`PAKTON Framework/API/README.md`](../../API/README.md) and [`deployment/README.md`](../../../deployment/README.md)
- Supabase credentials if API authentication is enabled

### Install and configure

```bash
yarn install
cp .env.example .env
```

Set the API URL in `.env`:

```text
# Direct local API
NEXT_PUBLIC_ARCHIVIST_API_URL=http://localhost:5001

# If using the checked-in nginx host configuration, use the API prefix:
# NEXT_PUBLIC_ARCHIVIST_API_URL=https://dev.pakton.site/api
```

The variable name is retained for compatibility with existing frontend code; it points to the PAKTON API, not to an Orchestrator service.

### Start

From `apps/web/`:

```bash
yarn dev
```

The client is available at `http://localhost:3000`. Start the API and worker before using document upload or chat. The frontend's Docker configuration is in `docker-compose.yml` and exposes port `3000`.

## Authentication and documents

When API authentication is enabled, the client sends the Supabase access token as `Authorization: Bearer ...`. A valid API session is still required for document-scoped operations. Upload supports `.pdf`, `.docx`, and `.txt` files; indexing completes asynchronously before querying.

## UI foundation and optional packages

The UI is derived from Open Canvas and retains upstream packages for editor, assistant, and compatibility features. Their presence in `package.json` does not mean that the corresponding upstream LangGraph server, web-search providers, or alternate model providers are part of the current PAKTON backend path.

For the production request map, see [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).
