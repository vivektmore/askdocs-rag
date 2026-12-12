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
