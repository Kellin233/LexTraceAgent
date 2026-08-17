# PAKTON Nginx configuration

This directory contains host-level nginx examples for the `pakton.site` and `dev.pakton.site` domains.

> **Deployment boundary:** the repository currently contains only a development Docker Compose topology. The production site file below also contains historical main/evaluation/examples routes; no corresponding production compose configuration is checked in. Verify host services before enabling it.

## Checked-in routes

### `dev.pakton.site`

| Public path | Upstream | Purpose |
|---|---|---|
| `/api/` | `http://localhost:5001` | PAKTON FastAPI; nginx removes the `/api` prefix and disables buffering for SSE |
| `/` | `http://localhost:3000` | v0.2 Next.js frontend |
| `/health` | nginx response | host proxy health response |

These ports match `deployment/development/docker-compose.dev.yml`. The PAKTON API exposes `/sessions`, `/index/document/`, `/task_status/{task_id}`, and `/query/stream_steps/sse`; no LangGraph service is required.

### `pakton.site`

The checked-in site file currently maps:

- `/api/` to the PAKTON API on `localhost:5001`;
- `/` to a historical main service on `localhost:8501`;
- `/evaluation/` to `localhost:3001`;
- `/examples/` to `localhost:8502`;
- `/health` to an nginx response.

The `8501`, `3001`, and `8502` services are not defined by the checked-in development compose file. Treat these routes as host-specific/historical until a production deployment topology is added and verified.

## Files

- `nginx.conf` — main nginx settings and rate-limit zones
- `dev.pakton.site` — development frontend/API reverse proxy
- `pakton.site` — production-domain example with unverified historical routes
- `SETUP_GUIDE.md` — installation, SSL, and route boundary notes

## Commands

```bash
sudo nginx -t
sudo systemctl reload nginx
sudo certbot certificates
```

Use `https://dev.pakton.site/api` (or `https://pakton.site/api`) as `NEXT_PUBLIC_ARCHIVIST_API_URL` when the matching host site is active. The variable name is retained for frontend compatibility and points to the PAKTON API, not an Archivist service.
