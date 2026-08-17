# LexTrace Nginx, SSL, and DNS setup

This guide describes the verified development reverse-proxy boundary. It does not define a production deployment: `deployment/production/` is TBD and no production compose file is checked in.

## Verified development topology

The checked-in development compose stack publishes:

- API: `localhost:5001`
- RabbitMQ management: `localhost:15672`
- PostgreSQL, Redis, and RabbitMQ broker ports remain internal to the compose network in `docker-compose.dev.yml`.

The host nginx site `dev.pakton.site` should expose:

```text
dev.pakton.site/api/  -> http://localhost:5001  (strip /api before proxying)
dev.pakton.site/health -> nginx health response
```

The `/api/` proxy must disable buffering so that LexTrace SSE routes continue to stream. The API itself uses bare paths such as `/sessions`, `/index/document/`, `/task_status/{task_id}`, and `/query/stream_steps/sse`; the public `/api` prefix is only the nginx boundary.

## Prerequisites

- Ubuntu/Debian host with nginx
- DNS record for the development hostname pointing to the host
- Ports 80 and 443 open to the host
- LexTrace development compose stack running and healthy
- Optional Let’s Encrypt certificate for the hostname

Do not expose PostgreSQL, Redis, RabbitMQ broker, or the Celery worker directly to the public internet.

## Install and enable nginx

```bash
sudo apt update
sudo apt install nginx
sudo cp deployment/nginx/nginx.conf /etc/nginx/nginx.conf
sudo cp deployment/nginx/dev.pakton.site /etc/nginx/sites-available/dev.pakton.site
sudo ln -s /etc/nginx/sites-available/dev.pakton.site /etc/nginx/sites-enabled/dev.pakton.site
sudo nginx -t
sudo systemctl reload nginx
```

Before obtaining a certificate, use an HTTP-only temporary server block or the ACME method appropriate for your host. Do not enable an SSL configuration that references certificates which do not exist yet.

## DNS and SSL

Create an `A` or `CNAME` record for the development hostname, then verify it resolves to the nginx host. Once DNS is ready:

```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d dev.pakton.site
sudo nginx -t
sudo systemctl reload nginx
sudo certbot renew --dry-run
```

The exact hostname and certificate paths are deployment-specific. Do not copy the production-domain examples into a development environment.

## Verification

```bash
curl -I https://dev.pakton.site/
curl -i https://dev.pakton.site/health
curl -i https://dev.pakton.site/api/health
```

Clients should call the LexTrace API with a base URL ending in `/api`, e.g. `https://dev.pakton.site/api`.

## Production boundary

`deployment/nginx/pakton.site` contains a host-specific example mapping `/api/` to port `5001`. No production compose topology is present. Treat that file as an operational artifact requiring verification, not as the current canonical production deployment description.

For the runtime component and endpoint map, see [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).
