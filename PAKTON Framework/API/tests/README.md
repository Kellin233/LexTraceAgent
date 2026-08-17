# API test scripts (test/demo only)

This directory contains local regression and integration scripts. It is **not** a production deployment and does not define an alternate API architecture.

> These scripts assume `ENABLE_AUTHENTICATION=false` unless you add the required bearer-token handling yourself. They still require a running API, Celery worker, PostgreSQL, RabbitMQ, and Redis. The default API base is `http://localhost:5001`.

## Coverage

- `test_api_calls.py` exercises asynchronous `/query/celery`, `/interrogation/`, `/research/`, and `/index/document/` flows, plus health/task polling.
- `test_query_sse.py` exercises `/query/sse` SSE streaming.
- `demo_frontend/` is a small React test client for `/query/sse`.

All document-scoped requests must use a valid `session_id` and at least one ready document. Create a session with `POST /sessions`, upload with `/index/document/`, and poll `/task_status/{task_id}` before running research/query tests. The exact request schemas are documented in [`../README.md`](../README.md) and [`../../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).

## Run locally

From this directory:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python test_api_calls.py
python test_query_sse.py
```

The scripts currently use a `BASE_URL` constant in source; changing `API_BASE_URL` in the shell alone does not override it unless the script is updated.

## Demo frontend

```bash
cd demo_frontend
npm install
./start.sh
```

The demo listens on `http://localhost:3012` by default. It is test-only and should not be confused with `PAKTON Framework/Frontend/v0.2`, the current Next.js client.

## Safety and troubleshooting

These tests can create sessions, upload files, enqueue Celery jobs, and write database state. Run them only against a disposable/local environment. Check API and worker logs when a task remains pending; do not run them against an unknown production database.
