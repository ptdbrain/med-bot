# Production deployment plan (closed beta on one Linux host)

Written 2026-11-16 after the owner said "làm luôn" (skipped the design questions). The choices below are the
assistant's calls, not agreements; change them here first.

## Intent and non-goals

Run the existing RAG service for a small, known group of learners and one or more administrators, on a single Linux
host, reachable over HTTPS. Not an open public service, not horizontally scaled (the index has one writer process),
not a medical device. Quality gates still fail and no label is human-reviewed (`docs/quality/release-checklist.md`):
this plan adds production plumbing, it does not change what may be claimed about answer quality.

## Calls

| Area | Call | Why / limit |
| --- | --- | --- |
| Host | Docker Compose on one VM; Caddy terminates TLS; only 80/443 public | single writer ⇒ one backend; Caddy gives certificates with no extra moving parts |
| Auth | Bearer API keys with roles `user` / `admin`; keys stored as SHA-256 in a file outside the repo; issued by an administrator | fits a closed group; no self-registration, no password reset, keys sit in the browser's session storage (XSS = key theft; CSP at the proxy) |
| Authorization | per route; `user`: chat, retrieve, list documents, agent, voice chat; `admin`: ingest, delete, jobs, eval, metrics, detailed health, original-file download | the original-file route returns whole source files, so users get it only if `RAW_DOWNLOAD_ROLE=user` |
| Fail closed | `DEPLOY_ENV=production` refuses to start without auth, without a real LLM/embedding/store, or with a wildcard/localhost CORS origin | prevents shipping the demo defaults |
| Rate limits | in-process token buckets per key (chat, ingest, default) and failed-auth lockout per client IP | valid because there is one backend process |
| Corpus | images contain no documents; the production corpus starts empty and an administrator ingests it | the current local corpus is a commercial textbook; whoever ingests must hold the rights |
| Observability | JSON logs with request IDs and key IDs (never bodies), Prometheus `/metrics` (admin, not routed by the proxy) | question text can be health data; it is not logged |
| Backups | consistent SQLite snapshots + raw files, hashed, verified with `check_index`; vectors in Qdrant are rebuilt from SQLite | SQLite is the source of truth |
| CI | GitHub Actions: backend lint+tests, web lint+tests+build, image builds, compose config | repo remote is GitHub |
| LLM runtime | unchanged: Ollama (CPU ≈ 10 s/answer) or the inference gateway; an optional compose profile runs Ollama | capacity for more than a few concurrent users needs a GPU or the gateway |

## Tasks (in order)

1. **Access control and hardening** (TDD): settings, API-key store + CLI, role dependencies on every route (a test
   fails when a route has none), rate limits, security headers, request IDs, docs off in production, fail-closed
   production validation, minimal public `/health` and `/ready`.
2. **Web**: send the key, ask for it on 401, keep it in session storage only, build with `NEXT_PUBLIC_API_URL=/api`.
3. **Containers**: hardened backend image (non-root), web image (Next standalone), `deploy/docker-compose.prod.yml`,
   `deploy/Caddyfile`, `deploy/env.production.example` (no secrets).
4. **Metrics**: `/metrics` (requests, latency, auth failures, rate-limit rejections, answer outcomes, job states).
5. **Backup / restore** scripts with verification and retention.
6. **CI** workflow.
7. **Runbook** `docs/runbooks/production.md` and `doctor --production`; run the stack locally (build, start,
   smoke over HTTPS with the internal CA, restart, backup + restore) and record what was and was not exercised.

Out of scope here: provisioning a real server or DNS, cloud accounts, a GPU, user accounts with passwords or SSO,
multi-tenant isolation of documents, an external WAF.

## Update: web on Vercel (same day, owner's decision)

The owner will host the web app on Vercel; documents are added later. Vercel cannot host the API (stateless
functions, 2–4 GB memory, 500 MB Python bundle; the API needs a persistent SQLite index, one background worker and
about 4 GB of models), so the API still needs one server. Calls: the browser calls the API directly on its own https
host (CORS via `FRONTEND_ORIGINS`, keys in a header) instead of through a Vercel rewrite, so per-address throttling
sees the learner; the web app sends its own security headers on Vercel (`web/lib/security-headers.ts`);
`deploy/docker-compose.api.yml` + `Caddyfile.api` run the API without the web container. The corpus starts empty.
Not done here: an actual Vercel deployment (needs the owner's account and a public API host).

## Update: the API runs on the owner's own computer (same day)

The owner asked whether their own computer can host the API ("máy tôi không làm được ngay à") and offered a Vercel
token. It can: 16 CPUs, 30 GB RAM, no GPU. It sits behind NAT, so ports 80/443 are not reachable from the internet and
the call is a Cloudflare Tunnel client inside the compose stack (`deploy/docker-compose.tunnel.yml`, pinned image,
nothing published on the host) with a plain-HTTP Caddy listener (`deploy/Caddyfile.tunnel`). The per-address sign-in
throttle needs the visitor's address, so Caddy trusts `Cf-Connecting-Ip` (only the tunnel container can reach it) and
rewrites `X-Forwarded-For` to that one value. A trial address (`--profile tunnel-quick`) needs no account but changes on
every start; a stable address needs a domain on Cloudflare (named tunnel, `TUNNEL_TOKEN`). Not done: the stable address and the
Vercel project (no token yet). The computer must stay on and online; that is the price of using it as the server.

## Update: stable address without a domain, web deployed (same day)

The owner has no domain, so the stable public name comes from Tailscale Funnel (`deploy/docker-compose.funnel.yml`,
`Caddyfile.funnel`): Caddy listens on the host's loopback address, Funnel publishes it with a certificate and sets
`X-Forwarded-For` to the visitor's address (verified from the internet, forged values are replaced). The web app was
deployed to Vercel (project `medtutor-web` in the owner's team, Root Directory unset, deployed from a staged copy of `web/`).
Caveats: Funnel's bandwidth limit is not published; the free plan's inclusion of Funnel was not confirmed from documentation but
worked on the owner's tailnet; the host and tailnet devices cannot test the site in Chrome (local-network blocking). The
Cloudflare Tunnel files stay as the alternative for an owner who has a domain.
