# Phase 9 operator guide

Run commands at the repository root with Docker Compose v2 or newer and Linux containers. These profiles serve the locked recommendations and published aggregate reports. They never call model providers. No training data, GPU, provider keys or research reruns are required.

| Mode | Entry | Data and access |
|---|---|---|
| Local | `docker compose up --build --wait -d` | Loopback 8080, workspace UUID, persistent SQLite, optional trusted local feedback. Keep off the internet. |
| Demo | `compose.production.yaml` | Public previews, model list and research. No database. History, sessions, metrics, routing writes and feedback are denied. |
| Private | Production file plus `compose.private.yaml` | One operator, HTTP Basic over TLS plus browser workspace UUID. Shared static shell and health probes are public. SQLite persists decisions. Provider feedback disabled. |

## Stage and verify

Use a trusted private copy of `modelroute-p7.zip`. On this development checkout the release can be copied from artifacts. In PowerShell run the following once.

```powershell
New-Item -ItemType Directory -Force release
Copy-Item artifacts/modelroute-p7.zip release/modelroute-p7.zip
docker compose -f compose.production.yaml up --build -d --wait
docker compose -f compose.production.yaml ps -a
```

An exited prepare job with code 0 is expected. It verifies the cached volume first, then tries the mounted archive and finally an optional trusted HTTPS source in MODELROUTE_BUNDLE_URL. A corrupt mounted ZIP fails startup. All four files must match the SHA-256 pins in backend/package.py before installation. The API rechecks the bytes before loading estimators. Keep the ZIP private pending redistribution review. Prefer the mounted ZIP. A signed URL passed by environment can remain visible in Docker metadata to host administrators. Use short-lived credentials and keep rendered configuration out of logs.

Local staging uses [HTTPS on localhost](https://localhost:9443) and a local certificate authority. For an isolated test, export its public root to a file and trust it for a single request. Keep the CA key private.

```bash
docker compose -f compose.production.yaml cp edge:/data/caddy/pki/authorities/local/root.crt ./staging.crt
curl --cacert staging.crt https://localhost:9443/health
npm --prefix frontend ci
node frontend/deploy-smoke.mjs
docker compose -f compose.production.yaml down
```

Use curl.exe in Windows PowerShell. The browser script uses Chrome and Node 22, accepts local test certificates only within its temporary browser context, and intentionally triggers a 429. Run it on staging only. Use the HTTPS port directly on localhost since the development port mapping differs from port 443.

## Private workspace

Use a different hostname and Compose project per mode. The following Linux example uses the same staging ports after stopping the demo. Generate a unique secret once and store it in a password manager. The parent directory restricts host access while the non-root API user needs read access to the [mounted Compose secret](https://docs.docker.com/compose/how-tos/use-secrets/).

```bash
mkdir -p secrets
chmod 700 secrets
test -e secrets/operator_password || openssl rand -hex 32 > secrets/operator_password
chmod 644 secrets/operator_password
docker compose -p modelroute-private -f compose.production.yaml -f compose.private.yaml up --build --wait -d
SMOKE_PASSWORD_FILE=secrets/operator_password SMOKE_PORT=9443 node frontend/deploy-smoke.mjs
```

The private smoke test creates one synthetic decision. Use username `operator` and the secret file contents. The [Basic authentication](https://fastapi.tiangolo.com/advanced/security/http-basic-auth/) password must be at least 32 characters. Browsers can cache credentials. Use a dedicated device and browser profile. Replace the secret and recreate the API to rotate. Keep private access behind a VPN or an IP allowlist. This profile has no per-user identity, MFA, account recovery or shared workspaces. Losing the workspace UUID loses access to its records.

## Publish the demo on a single host

1. Use a patched Docker host with persistent storage. Review dataset and model rights, scan the built images, retain the tested image digests and archive, and restrict administrative access. Keep the API and database unexposed.
2. Point DNS to the host and allow inbound TCP 80 and 443 for Caddy. Copy deploy/example.env to .env.production. Set DOMAIN to the bare public hostname, BIND_IP to 0.0.0.0, HTTP_PORT to 80 and HTTPS_PORT to 443. Keep the certificates volume across upgrades.
3. Run the commands below. Only the edge publishes ports. Confirm a valid certificate without bypassing verification. Replace the sample hostname in both probes.

```bash
docker compose --env-file .env.production -f compose.production.yaml config --quiet
docker compose --env-file .env.production -f compose.production.yaml up --build --wait -d
curl -fsS https://demo.example.org/health
curl -i https://demo.example.org/api/history
```

Expect ready with mode demo and a 403 for history. Confirm the HTTP redirect, compare a sample, inspect all 11 candidates and open Research Lab. For a short walkthrough, change the Balanced cap to zero to demonstrate abstention, then switch to Maximum Quality. Explain that prices and scores are historical estimates.

## Operate and recover

- Monitor GET /live for process availability and GET /health for loaded artifacts and, in private mode, database connectivity. Alert on repeated failures, rising latency, 5xx responses, 429 spikes, low disk space, expired certificates and cleanup_failed logs. Private GET /api/metrics exposes process counters since startup. Check container health and logs with the same Compose flags used at startup. Health status alone does not restart a hung process.
- [Caddy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy) overwrites the client key with its direct peer. [Nginx](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html) limits compare, route, session and feedback paths to 30 requests/minute per address with burst 8 and 10 requests/second aggregate with burst 15. Other API reads allow 5/second per address with burst 20. Bodies are capped at 64 KB at ingress, prompts at 12,000 characters. The API defaults to four concurrent requests per process. Avoid another proxy without reviewing trusted client IP handling. Shared IPs may share limits. Add upstream abuse protection before scaling.
- Raw prompts are processed on the server. Avoid sensitive inputs, tracing payloads, query strings with secrets and external request-body logging. Private SQLite stores decisions, costs and session state. It runs cleanup at startup and daily. Default retention is 30 days. An active budget window keeps its full history until inactivity. Legacy sessions get a grace period at first maintenance. Expired decisions and linked feedback are deleted together. For a dry run append `exec api python -m backend.retention --days 30` to the private Compose command in place of `up ...`. Add `--apply` only after reviewing counts and backups. Local retention is disabled by default.
- Back up private data with writes paused. Stop the private stack using `stop`, archive the records volume with restricted access and verify a restore in isolation. Apply a separate backup expiry policy. For rollback restore the previous configuration, pinned images and matching trusted ZIP, restore the database snapshot if required, then restart and verify readiness. Preserve volumes during rollback. Use one API process and one replica per SQLite database.
- CI validates both profiles and builds images. On pushes to main the private GitHub Actions secret MODELROUTE_BUNDLE_URL enables the trusted release and Chrome smoke checks. A skipped artifact step does not certify a release. No job publishes images or changes a host.
