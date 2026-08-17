# LexTrace Nginx configuration

This directory contains host-level nginx examples for the `pakton.site` and `dev.pakton.site` domains.

> **Deployment boundary:** the repository currently contains only a development Docker Compose topology. The production site file below has no corresponding production compose configuration checked in. Verify host services before enabling it.

## Checked-in routes

### `dev.pakton.site`

| Public path | Upstream | Purpose |
|---|---|---|
| `/api/` | `http://localhost:5001` | LexTrace FastAPI; nginx removes the `/api` prefix and disables buffering for SSE |
| `/health` | nginx response | host proxy health response |

These ports match `deployment/development/docker-compose.dev.yml`. The LexTrace API exposes `/sessions`, `/index/document/`, `/task_status/{task_id}`, and `/query/stream_steps/sse`; no LangGraph service is required.

### `pakton.site`

The checked-in site file maps `/api/` to the LexTrace API on `localhost:5001` and `/health` to an nginx response. The production domain is a deployment target that must be verified against a real deployment topology before enabling.

## Files

- `nginx.conf` — main nginx settings and rate-limit zones
- `dev.pakton.site` — development API reverse proxy
- `pakton.site` — production-domain example
- `SETUP_GUIDE.md` — installation, SSL, and route boundary notes

## Commands

```bash
sudo nginx -t
sudo systemctl reload nginx
sudo certbot certificates
```

Use `https://dev.pakton.site/api` (or `https://pakton.site/api`) as the base URL for the LexTrace API when the matching host site is active.
