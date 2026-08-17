# PAKTON Deployment

This directory contains the checked-in development deployment configuration and deployment scripts for the current PAKTON runtime. The authoritative runtime wiring is documented in [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).

> **Scope:** `deployment/development/` is the only environment configuration currently present in this repository. `deployment/production/` is reserved for future configuration (TBD); the files here do not prove a production topology or public-domain deployment.

## Directory structure

```text
deployment/
├── development/
│   ├── config.orchestrator.yaml       # runtime component configuration
│   ├── config.research_agent.yaml     # runtime component configuration
│   ├── config.evidence_agent.yaml     # runtime component configuration
│   ├── create-env-files.sh
│   ├── deploy-dev.sh
│   └── docker-compose.dev.yml
├── production/                     # reserved/TBD
├── nginx/                          # optional host reverse-proxy documentation/config
└── env/                            # git-ignored environment files
```

The three YAML files are **component configurations mounted into the API and Celery worker**. They are not definitions for three independent Orchestrator, ResearchAgent, and EvidenceAgent service containers.

## Development container topology

`development/docker-compose.dev.yml` runs:

| Container | Responsibility | Exposed host port |
|---|---|---:|
| `pakton-dev-api` | FastAPI API and migration startup | `5001` |
| `pakton-dev-worker` | Celery document, evidence, and ResearchAgent tasks | internal |
| `pakton-dev-frontend` | Next.js v0.2 client | `3000` |
| `pakton-dev-postgres` | PostgreSQL/pgvector/ParadeDB data store | internal |
| `pakton-dev-rabbitmq` | Celery broker and management UI | `15672` (management) |
| `pakton-dev-redis` | Celery result backend | internal |

There are no separate containers for the three logical framework roles. The API and worker load the packages as needed for the selected endpoint.

## Configuration and environment files

`create-env-files.sh` creates the files consumed by the compose deployment. The component-specific files (`orchestrator.env`, `research_agent.env`, and `evidence_agent.env`) configure code loaded by the API/worker; they do not represent separately deployed agents. The compose file also consumes `api.env` and `frontend.env`.

Set the database, broker/result backend, model credentials, document root, and BGE-M3 revision before indexing. See the component examples in `development/` and [`PAKTON Framework/API/README.md`](../PAKTON%20Framework/API/README.md).

## Local development

From the repository root, prepare the environment directory expected by the compose file, then start the development stack using the deployment script or compose file used by your deployment environment. The API waits for PostgreSQL and applies Alembic migrations before serving requests.

After the stack is healthy:

- API health: `http://localhost:5001/health`
- Frontend: `http://localhost:3000`
- RabbitMQ management: `http://localhost:15672`

The v0.2 frontend creates sessions, uploads documents, polls task status, and streams query steps from the PAKTON API. It does not require a LangGraph server.

## Request flow

```text
Frontend/client
  -> API (5001)
       -> PostgreSQL session/job/document state
       -> RabbitMQ -> Celery worker
            -> Docling V2 indexing, or
            -> EvidenceAgent-only evidence, or
            -> ResearchAgent + EvidenceAgent research
       -> Redis task results
```

For endpoint selection and session-scoped behavior, see [`PAKTON Framework/API/README.md`](../PAKTON%20Framework/API/README.md) and [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).

## Nginx boundary

Nginx is an optional host reverse proxy. The checked-in development compose ports are `3000` for the frontend and `5001` for the API; the old `8501` Streamlit, evaluation, and examples routes are not part of this runtime description. Before deploying a public reverse proxy, verify the active site configuration against the compose file and API routes. See [`nginx/README.md`](nginx/README.md) for the currently documented boundary.

## Production status

A production deployment directory is not yet checked in. Treat public-domain, SSL, and host-specific instructions as deployment-specific operational notes, not as evidence of a second runtime architecture. Do not infer separate agent services from the component configuration filenames.
