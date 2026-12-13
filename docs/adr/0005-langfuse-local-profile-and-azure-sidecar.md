# 0005. Local Langfuse profile and scale-to-zero Azure pgvector sidecar
- Status: Accepted
- Date: 2026-12-12

## Context
Tracing RAG spans visually is valuable during development and tuning, while Azure Container Apps should scale to zero and stay within a low monthly budget.

## Decision
Run self-hosted Langfuse locally via an optional Docker Compose profile (`--profile tracing`), and keep Azure lean with a scale-to-zero Container App, an ephemeral `pgvector/pgvector:pg16` sidecar bootstrapped on cold start, structured JSON logs, and optional `LANGFUSE_*` env vars.

## Alternatives considered
- Deploying self-hosted Langfuse + managed Postgres on Azure: adds always-on stateful containers and raises idle monthly cost.
- Dropping tracing altogether: loses span-level inspection when debugging retrieval and prompt changes.

## Consequences
Idle Azure cost stays near zero, while local developers can turn on full tracing with one flag. On Azure, runtime uploads and `query_log` reset on scale-to-zero; moving to managed Postgres is a connection-string change when persistence is needed.

## Update 2026-12-13
- The Python SDK is pinned to `langfuse>=2.57,<3` so it matches the v2 tracing calls in `tracing.py` and the self-hosted `langfuse/langfuse:2.x` server (SDK v3+ is OpenTelemetry-based and needs a v3 server).
- Traces are batched by the SDK's background thread; the app no longer flushes per request, and flushes once on shutdown.
- Langfuse uses its own `langfuse` database (created by the one-shot `langfuse-db` service) so its migrations never touch the app schema, and the app reaches it at `http://langfuse:3000` inside the compose network.
