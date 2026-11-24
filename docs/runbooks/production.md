# Production runbook (closed beta on one Linux host)

Scope and choices: `docs/superpowers/plans/2026-11-16-production-deployment.md`. This is for a **small, known group**
of learners and one or more administrators. It is not an open public service, it runs as **one backend process**
(the index has a single writer), and it is **not a medical device**. Answer quality is still unreviewed
(`docs/quality/release-checklist.md`): say so to the people you invite.

## 0. Before you deploy: three decisions that are yours

1. **Rights to the corpus.** The images contain no documents. Whoever ingests a document must hold the right to
   show excerpts of it to the group. The local development corpus is mostly a commercial textbook: do not ingest it
   for other people unless you have that right. `RAW_DOWNLOAD_ROLE=admin` (the default in the template) keeps
   learners from downloading whole original files; they still see cited excerpts.
2. **Who gets a key.** There are no accounts or passwords: an administrator issues API keys (section 4). Anyone
   holding a key can ask unlimited questions within the rate limits and sees every ingested document's excerpts.
3. **What you tell users.** Answers carry the study-only disclaimer, but quality gates currently fail
   (coverage 0.81 vs 0.85, refusal precision 0.46 vs 0.95 on draft labels). Present this as a beta for learning.

## 1. Host

- A Linux host with Docker (Compose v2) and 8 GB RAM free for the backend (BGE-M3 + cross-encoder on CPU) plus the
  generator: the 4B model needs about 4 GB more. On CPU an answer takes about 10 s (p95 15 s); more than a few
  concurrent users need a GPU or the inference gateway (`services/inference_gateway/README.md`).
- DNS: an A/AAAA record for the public host name pointing at the host; ports 80 and 443 open (80 is needed for
  certificate issuance and redirects).
- Models are provisioned once and mounted read-only: BGE-M3 under `MODELS_DIR/bge-m3`
  (`huggingface-cli download BAAI/bge-m3 --local-dir $MODELS_DIR/bge-m3`), and the reranker into the `hf_cache`
  volume on first use (or copy the Hugging Face cache). Set `HF_HUB_OFFLINE=1` in `.env.production` once cached.

## 2. Configure

```bash
cp deploy/env.production.example deploy/.env.production    # git-ignored; contains no secrets
$EDITOR deploy/.env.production                              # SITE_ADDRESS, ACME_EMAIL, ALLOWED_HOSTS, MODELS_DIR
```

With `DEPLOY_ENV=production` the service **refuses to start** unless: auth is on with at least one active key,
the generator and embedding are real (not mock/lexical), the vector store is not `memory`, CORS origins are https
and not localhost, `ALLOWED_HOSTS` is set, and agent URL ingestion is off. Check without starting:

```bash
docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.production run --rm --no-deps backend \
  python -m scripts.doctor --profile local --production
```

## 3. Start

```bash
export COMPOSE="docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.production"
$COMPOSE build
# first administrator key BEFORE the first start (the service needs one to boot):
$COMPOSE run --rm --no-deps backend python -m scripts.manage_api_keys \
  --file /app/secrets/api_keys.json create --id admin --role admin
$COMPOSE up -d                       # add --profile ollama (local generator) and/or --profile qdrant
$COMPOSE ps && curl -s https://$SITE/api/health
```

The key is printed once. Keep it in a password manager. Generator: either Ollama on the host
(`OLLAMA_BASE_URL=http://host.docker.internal:11434`, listening on an address the container can reach) or
`--profile ollama` with `OLLAMA_BASE_URL=http://ollama:11434` and the model pulled into its volume
(`$COMPOSE exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M`).

## 4. Keys

```bash
$COMPOSE exec backend python -m scripts.manage_api_keys --file /app/secrets/api_keys.json create --id lan --role user
$COMPOSE exec backend python -m scripts.manage_api_keys --file /app/secrets/api_keys.json list
$COMPOSE exec backend python -m scripts.manage_api_keys --file /app/secrets/api_keys.json disable --id lan
```

**Document groups.** A key reads public documents plus those of its groups (an admin reads everything):
`create --id lan --role user --groups k64`, later `set-groups --id lan --groups k64,lab-2` (`--groups ''` = public
only). The change applies on the next request.

A disabled key stops working on the next request, with no restart. Issue one key per person so a revoked key
costs one person, not the group. The log names the key ID, never the key. Each client address may present 10 wrong
keys per minute (`AUTH_FAILURES_PER_MINUTE`); after that every request from it, even with a valid key, gets 429 and
a `Retry-After` until its allowance refills (about 6 s per attempt). A shared network address shares that allowance.

## 5. Load documents (administrator)

Open the site, enter the admin key, use the Ingest page, or from a shell:

```bash
$COMPOSE exec backend python -m scripts.ingest_directory /app/data/incoming --wait --json
```

To restrict a document, fill "Nhóm được xem" on the Ingest page (form field `groups` of `POST /ingest/jobs`): the
groups are stored before it is published. Change them later on the Documents page (admin) or with
`PUT /documents/{doc_id}/access` `{"groups": [...]}`; an empty list makes it public. Groups stay with the document
across new revisions.

Scanned PDFs need `OCR_PROVIDER=tesseract` (installed in the image); without it they end as `needs_review`. Check
the index afterwards: `$COMPOSE exec backend python -m scripts.check_index --read-only --json`.

## 6. Monitor

- `GET /health` (liveness; the container healthcheck uses it) and `GET /ready` (503 when a provider or the active
  index generation is not usable). Anonymous callers see only the status; an admin key adds the details.
- Logs: `$COMPOSE logs -f backend`: one JSON object per line. Access lines hold method, route template, status,
  duration, key ID and request ID. **Never** the question, the query string or the answer. Do not add a proxy
  access log or `uvicorn --access-log`: query strings can hold questions.
- Metrics: `GET /metrics` (Prometheus text, admin key). The proxy answers 404 for it on the public name; scrape it
  from another container on the `stack` network. Useful series: `medtutor_http_requests_total{status="5xx"}`,
  `medtutor_http_request_duration_seconds` (chat p95), `medtutor_chat_outcomes_total{outcome="failed|unavailable"}`,
  `medtutor_rate_limited_total`, `medtutor_auth_failures_total`, `medtutor_ingest_jobs{state="failed"}`.
- Where the time goes: `medtutor_stage_duration_seconds{stage}` (retrieve.dense, rerank, generate, verify ...),
  `medtutor_llm_calls_total{purpose,outcome}` (generate, judge; ok, error, timeout), `medtutor_llm_tokens_total`,
  `medtutor_llm_cost_usd_total` (set `LLM_PRICE_INPUT_PER_MTOK` / `LLM_PRICE_OUTPUT_PER_MTOK` for a hosted model).
  Each chat request also logs one `medtutor.trace` line (stage milliseconds, model calls, tokens; never the
  question), and its `trace_id` is the answer's `validation.trace_id`.
- Traces in a UI: build with `INSTALL_OTEL=true`, set `OTEL_EXPORTER_OTLP_ENDPOINT` (for example a Phoenix or Jaeger
  container on the `stack` network, `http://phoenix:6006`) and restart the backend. Export failures are logged and
  never affect answers.
- `exec` refused with "write to /proc/self/oom_score_adj" (podman 6.2.0 / crun 1.31, rootless, containers created through
  the API): health checks and `exec` backups fail although the service answers. Set `oom_score_adj: 200` (the user
  session's value) per service in a local override and recreate; build with `podman build` if BuildKit is affected.
- Langfuse: build with `INSTALL_LANGFUSE=true`, put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
  `LANGFUSE_BASE_URL` in `.env.production` and recreate the backend (the container needs outbound https and DNS).
  Timings, tokens, cost and scores are sent; never text. LangGraph: `INSTALL_LANGGRAPH=true` and
  `AGENT_ENGINE=langgraph`; the service refuses to start if the package is missing.
- Load: `python -m scripts.load_test --base-url http://127.0.0.1:8080 --host-header <public name> --key-file <file>
  --concurrency 2 --requests 6 --stream` (each request counts against the key's chat limit).

## 7. Backups

```bash
# nightly (cron or a systemd timer on the host):
$COMPOSE exec -T backend python -m scripts.backup_index --dest /app/data/backups --keep 7
# then copy it OFF the host (a backup on the same disk does not survive the disk):
docker cp "$($COMPOSE ps -q backend)":/app/data/backups ./offsite/$(date +%F)
```

A backup is SQLite snapshots + raw files + a hashed manifest, verified when written. It does not include learner
sessions (they hold questions) or Qdrant (rebuilt from SQLite). It contains the corpus: protect it like the corpus.

**Restore** (service stopped; try it on a spare machine before you need it):

```bash
$COMPOSE stop backend
$COMPOSE run --rm --no-deps backend python -m scripts.restore_index /app/data/backups/medtutor-backup-<stamp> --replace
$COMPOSE run --rm --no-deps backend python -m scripts.check_index --read-only --json
# with Qdrant: run `python -m scripts.reindex_vectors --clear` before check_index
$COMPOSE start backend
```

`--replace` moves the current index to `replaced-by-restore-<time>/`; nothing is deleted.

## 8. Upgrade and roll back

```bash
git pull && $COMPOSE build && $COMPOSE up -d       # take a backup first
```

Chunking, tokenizer or embedding changes need a re-ingest or an index rebuild (`CLAUDE.md`, "Configuration model").
To roll back the code: check out the previous commit and rebuild; to roll back data: restore the backup.

## 9. Web on Vercel, API on your server

Vercel can host the web app (`web/`), but **not the API**. A Vercel Function is stateless and limited in memory
(2 GB on Hobby, 4 GB on Pro), duration (300 s by default, 800 s at most on Pro) and bundle size (500 MB for Python)
([limits](https://vercel.com/docs/functions/limitations), [Python bundle size](https://vercel.com/changelog/python-vercel-functions-bundle-size-limit-increased-to-500mb)),
while this API keeps its index in SQLite on a disk that must persist, runs one background ingest worker, and loads
about 4 GB of models (BGE-M3 alone is 4.3 GB). So you still need one server for the API; the sections above apply to it.

1. **API host.** Point a host name such as `api.example.org` at the server. It must be **https** with its own name:
   a page served over https cannot call a plain-http API.
2. **Configure.** `cp deploy/env.production.vercel.example deploy/.env.production`; set `SITE_ADDRESS` and
   `ALLOWED_HOSTS` to the API host name and `FRONTEND_ORIGINS` to the web app's origin exactly as the browser shows
   it (`https://your-project.vercel.app`, no path, no trailing slash; add the custom domain too, if any).
3. **Start the API only:**
   ```bash
   export COMPOSE="docker compose -f deploy/docker-compose.prod.yml -f deploy/docker-compose.api.yml --env-file deploy/.env.production"
   $COMPOSE build && $COMPOSE run --rm --no-deps backend python -m scripts.manage_api_keys \
     --file /app/secrets/api_keys.json create --id admin --role admin && $COMPOSE up -d
   curl -s https://api.example.org/health        # {"status":"ok"}
   ```
   (The API has no `/api` prefix on its own host: its routes are `/chat`, `/documents`, ...)
4. **Vercel project.** Import the repository; **Root Directory: `web`**; Framework: Next.js; Node 22. Environment
   variable (Production): `NEXT_PUBLIC_API_URL=https://api.example.org`. It is inlined at build time, so change it
   and **redeploy**. The app sends its own security headers (`web/lib/security-headers.ts`), including a CSP that
   allows connections only to itself and that API origin.
5. **Check:** open the Vercel URL, enter a key, ask a question. If the page says it cannot reach the server, the
   usual causes are `FRONTEND_ORIGINS` not matching the page's origin exactly, or `NEXT_PUBLIC_API_URL` not set
   before the build.

Why the browser calls the API directly and not through a Vercel rewrite: the API sees each learner's address (the
sign-in throttle works per address), and large uploads and long answers do not pass through another hop. A rewrite
to an external origin would work for answers (Vercel waits up to 120 s for the first byte,
[limits](https://vercel.com/docs/limits)) but every caller would then look like Vercel's addresses.

Preview deployments have other origins and are refused by CORS unless listed in `FRONTEND_ORIGINS`.

### 9.1 The API machine has no public address (home or office computer behind NAT)

Ports 80/443 are not reachable from the internet there, so the stack dials out instead: a Cloudflare Tunnel client
(`cloudflared`, pinned image) runs inside the compose network and Cloudflare terminates TLS. No port is published on the
host. Files: `deploy/docker-compose.tunnel.yml`, `deploy/Caddyfile.tunnel`, `deploy/env.production.tunnel.example`.

```bash
cp deploy/env.production.tunnel.example deploy/.env.production && chmod 600 deploy/.env.production
export COMPOSE="docker compose -f deploy/docker-compose.prod.yml -f deploy/docker-compose.api.yml -f deploy/docker-compose.tunnel.yml --env-file deploy/.env.production"
```

- **Stable address (use this for the real deployment).** Needs a domain whose DNS is on Cloudflare. In the dashboard
  (Zero Trust > Networks > Tunnels) create a tunnel, add the public host name `api.example.org` with the service
  `http://caddy:8080`, and copy the tunnel token into `TUNNEL_TOKEN` in `.env.production`; set `ALLOWED_HOSTS` to the
  host name. Start: `$COMPOSE --profile tunnel --profile ollama up -d --build`.
- **Trial address, for a first end-to-end test.** `--profile tunnel-quick` needs no account and prints a random
  `https://….trycloudflare.com` address in `docker logs medtutor-cloudflared-quick-1`. The address **changes every time
  the tunnel starts**, and Cloudflare offers it for testing only; with `NEXT_PUBLIC_API_URL` baked into the Vercel build,
  the web app would have to be rebuilt each time. Use `ALLOWED_HOSTS=localhost,*.trycloudflare.com`. Stop it
  (`docker compose … --profile tunnel-quick stop cloudflared-quick`) when the test is done.
- **Visitor address.** The sign-in throttle works per visitor address. Behind a tunnel every connection comes from the
  tunnel container, so `Caddyfile.tunnel` takes the visitor from `Cf-Connecting-Ip` (trusted only because nothing but
  the tunnel container can reach Caddy) and rewrites `X-Forwarded-For` to that single value. Checked through the public
  internet: a forged `X-Forwarded-For` does not change the address that is throttled, and a forged `Cf-Connecting-Ip` is
  refused by Cloudflare itself (403). Do not publish Caddy's port on the host in this mode: that would let a caller
  pick its own address.
- **Machine conditions.** The site is up only while the computer is on, awake and online. Disable suspend, and keep
  `systemctl --user enable --now podman.socket podman-restart.service` plus `loginctl enable-linger $USER` so the
  stack comes back after a reboot. The backend (8 GB limit) and the generator (about 4 GB) use the machine's RAM.
- **SELinux and NTFS.** On an SELinux host the files containers read must be on a filesystem that can be labelled
  (`:z` on the mounts). A checkout on an NTFS disk cannot be: keep the models, the Hugging Face cache and a copy of
  `Caddyfile.tunnel` on a Linux filesystem and point the mounts there with a local override file outside the repository.

### 9.2 No public address and no domain: Tailscale Funnel

Funnel gives the machine a stable public https name (`https://<machine>.<tailnet>.ts.net`) with a certificate from
Tailscale; it needs no open port. Files: `deploy/docker-compose.funnel.yml`, `deploy/Caddyfile.funnel`,
`deploy/env.production.funnel.example`.

1. Install and sign in: `sudo dnf install tailscale && sudo systemctl enable --now tailscaled && sudo tailscale up`, then
   `sudo tailscale set --operator=$USER`. In the admin console turn on MagicDNS and HTTPS certificates, and approve
   Funnel for the tailnet (the first `tailscale funnel` prints the link). Funnel has non-configurable bandwidth limits
   and listens only on ports 443, 8443 and 10000 ([docs](https://tailscale.com/kb/1223/funnel)).
2. `cp deploy/env.production.funnel.example deploy/.env.production`; set `ALLOWED_HOSTS` (and `SITE_ADDRESS`) to the
   machine name (`tailscale status --json | jq -r .Self.DNSName`, no trailing dot) and `FRONTEND_ORIGINS` to the web
   app's origin.
3. `docker compose -f deploy/docker-compose.prod.yml -f deploy/docker-compose.api.yml -f deploy/docker-compose.funnel.yml --env-file deploy/.env.production --profile ollama up -d --build`
   (Caddy listens on `127.0.0.1:8080` only), create the first admin key as in section 3, then
   `tailscale funnel --bg --https=443 http://127.0.0.1:8080` (`--bg` keeps it across reboots; `tailscale funnel --https=443 off` stops it).
4. **Visitor address.** Checked from the internet: Funnel sets `X-Forwarded-For` to the visitor's address and replaces
   any value the visitor sent; `Caddyfile.funnel` trusts it (only local processes can reach the loopback port) and strips
   the `Tailscale-User-*` identity headers. A forged `Tailscale-User-Login` from outside never arrives.
5. **After editing `deploy/Caddyfile.funnel`** (for example the `/chat/stream` route that disables compression and
   buffering), copy it to wherever the running Caddy reads it from (a labelled directory on SELinux hosts whose repo
   lives on a filesystem without labels) and recreate Caddy.
6. **Testing from the host or from a device on your tailnet.** Those devices resolve the machine name to its private
   tailnet address, so Chrome treats the API as a local-network address and blocks the call from the Vercel page
   ("Permission was denied for this request to access the `local` address space"). Outside visitors resolve the public
   address and are not affected. Test from a device that is not on the tailnet (a phone on mobile data), or allow the
   browser's local-network permission prompt.

### 9.3 Deploying the web app to Vercel from the command line

The project was created in the owner's team with the Vercel API (`medtutor-web`, Node 22, framework Next.js, **Root
Directory unset**, Vercel Authentication off so learners need no Vercel account; the app's own access key is the gate).
`NEXT_PUBLIC_API_URL` is a Production environment variable. To redeploy without Git, stage a clean copy of `web/`
(no `node_modules`, `.next` or `.env*`) and deploy that folder:

```bash
rsync -a --exclude node_modules --exclude .next --exclude '.env*' --exclude .vercel web/ "$STAGE/" && cd "$STAGE"
VERCEL_TOKEN=$(cat ~/.config/medtutor/vercel-token) VERCEL_ORG_ID=<team id> VERCEL_PROJECT_ID=<project id> \
  npx --yes vercel@65.16.0 deploy --prod --yes
```

Deploying from the repository root with the CLI would upload the whole checkout, including `data/` and the models: do not.
With Vercel's Git integration instead, set the project's Root Directory to `web`. Changing `NEXT_PUBLIC_API_URL`
needs a redeploy. The production address is the project's alias (`medtutor-web-beta.vercel.app`); list exactly that origin in
`FRONTEND_ORIGINS`. Revoke the Vercel token when you are done (vercel.com/account/tokens).

## 10. What was and was not verified

Verified in development: the test suite under Python 3.11 and 3.15; access control, rate limits, logging and
metrics by automated tests; images built with rootless Podman; the stack started with the Podman socket, both with
the web container behind Caddy and API-only with calls from a Vercel-style origin (see the "Production deployment"
section of `docs/quality/release-checklist.md` for the exact results), and, on the owner's own computer, the API
through a Cloudflare trial tunnel and through Tailscale Funnel over the public internet (sections 9.1, 9.2), and the deployed Vercel site in headless Chrome as an outside visitor (key prompt, sign-in, one cited answer). Not verified: a real
public host with a certificate from Let's Encrypt, a named Cloudflare tunnel, a phone or second computer outside your network,  a browser session (the key prompt,
opening an original under the CSP), behaviour under concurrent load, a restore on a second machine, and off-site backup copies.
