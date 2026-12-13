# AskDocs RAG review fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every feature the README promises work, and make the evaluation measure what it says.

**Architecture:** Small, local fixes in the existing flat modules; one new internal result type in `rag.py`
so the eval harness sees retrieved chunks; one new Testcontainers eval test.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy 2, pgvector, Testcontainers, Ragas 0.4 collections, Langfuse SDK v2.

**Spec:** `docs/superpowers/specs/2026-12-13-review-fixes-design.md`

## Global Constraints

- Definition of done (CLAUDE.md): `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest` pass; coverage >= 80%.
- Never call live LLMs in tests; use `FakeLLMProvider` / `FakeEmbedder` or stubs.
- Never edit migration `0001`; no new frameworks; public repo: no secrets or real resource config.
- A bug fix comes with a regression test.

## Review Focus

- Upload larger than `MAX_UPLOAD_BYTES` must 422 without reading the rest (Task 2 test).
- A provider 200 response that is not JSON, or lacks `choices`/`data`, must give 503 not 500 (Task 3 test).
- A provider failure on `/ask` must leave exactly one `query_log` row with `outcome=error` (Task 4 test).
- A Markdown heading path longer than 255 chars must ingest (Task 1 test).
- Tracing enabled but Langfuse unreachable must not fail or slow `/ask` (Task 5 test).

---

### Task 1: Ingestion robustness (headings, titles, batching)

**Files:** Modify `src/askdocs/chunking.py`, `src/askdocs/ingest.py`, `src/askdocs/providers.py`; Test `tests/unit/test_chunking.py`, `tests/unit/test_providers.py`

- [ ] Test `test_section_path_truncated_to_column_width`: three nested 120-char headings -> every `draft.section` has `len <= 255`.
- [ ] Test `test_long_title_truncated`: `ingest_document` title of 400 chars stores 255 (unit, fake session not needed: assert `clip_title()` result).
- [ ] Implement `SECTION_MAX_CHARS = 255` in `chunking.py` (clip with trailing "..."); `clip_title(title: str) -> str` in `ingest.py` used by `ingest_document`.
- [ ] Test `test_azure_embed_batches_requests`: 130 texts -> 3 POSTs (64/64/2), vectors in order.
- [ ] Implement `EMBED_BATCH_SIZE = 64` loop in `AzureOpenAIEmbedder.embed` and `OllamaEmbedder.embed`.

### Task 2: Upload endpoint off the event loop

**Files:** Modify `src/askdocs/api.py`; Test `tests/integration/test_api_contract.py`

- [ ] Test `test_upload_over_limit_rejected_without_full_read`: limit 1024, 4096-byte body -> 422; reader stub records bytes read <= 1025.
- [ ] Implement: `raw = await file.read(settings.max_upload_bytes + 1)`; run `_require_key`, parsing and ingest via `starlette.concurrency.run_in_threadpool`.

### Task 3: Provider response errors -> ProviderError

**Files:** Modify `src/askdocs/providers.py`; Test `tests/unit/test_providers.py`

- [ ] Tests: non-JSON 200 body, chat response with `choices: [{}]`, embed item without `embedding` -> `ProviderError`.
- [ ] Implement: `resp.json()` ValueError -> ProviderError; wrap response-shape access in `try/except (KeyError, IndexError, TypeError, ValueError)`.

### Task 4: /ask transactions, error logging, request_id on 503

**Files:** Modify `src/askdocs/rag.py`, `src/askdocs/api.py`, `src/askdocs/eval_runner.py`; Test `tests/unit/test_rag_and_ingest.py`, `tests/integration/test_api_contract.py`

**Interfaces — Produces:**
- `@dataclass(frozen=True) class RagResult: response: AskResponse; retrieved: list[RetrievedChunk]`
- `run_rag(*, question, strategy, settings, embedder, llm, tracer, retrieve: Callable[[str, list[float], ChunkingMode, int], list[RetrievedChunk]]) -> RagResult` (no DB writes; raises `ProviderError`)
- `answer_question(...)` keeps its signature; wraps `run_rag`, writes `query_log` (ok/refused/error) in a separate short write; on `ProviderError` writes `outcome=error` then re-raises `ProviderError` with `request_id` attribute.
- `ProviderError.request_id: str | None`

- [ ] Test: LLM stub raising `ProviderError` -> `/ask` 503 JSON has `request_id`, and a `query_log` insert with `outcome=error` was executed.
- [ ] Implement: retrieval in a read session that is closed before the LLM call; log insert in its own `session.begin()`.

### Task 5: Langfuse tracing that works

**Files:** Modify `pyproject.toml`, `uv.lock`, `src/askdocs/tracing.py`, `src/askdocs/cli.py`, `compose.yaml`, `docs/adr/0005-*.md`; Test `tests/unit/test_eval_cli_tracing.py`

- [ ] Pin `langfuse>=2.57.0,<3`; `uv lock`.
- [ ] Test `test_tracer_does_not_flush_per_request` and `test_tracer_shutdown_flushes` with a stub client.
- [ ] Implement `Tracer.shutdown() -> None`; call it from the FastAPI lifespan shutdown.
- [ ] compose: langfuse gets its own DB (`langfuse`) via an init SQL mounted into postgres; app/migrate get `LANGFUSE_HOST: ${LANGFUSE_HOST:-http://langfuse:3000}`.

### Task 6: Ollama profile and env passthrough

**Files:** Modify `compose.yaml`, `README.md`, `CLAUDE.md`

- [ ] Add `PROVIDER: ${PROVIDER:-fake}`, `EMBEDDING_DIMENSIONS: ${EMBEDDING_DIMENSIONS:-1536}` to the shared environment anchor.
- [ ] Add `ollama-pull` (profile `ollama`, same image, `ollama pull` both models against `ollama:11434`), healthcheck on `ollama`; `migrate.depends_on.ollama-pull: {condition: service_completed_successfully, required: false}`.
- [ ] Verify: `docker compose config` with and without `--profile ollama` parses; default stack still comes up.

### Task 7: Rate limiting behind ingress

**Files:** Modify `src/askdocs/config.py`, `src/askdocs/auth.py`, `src/askdocs/cli.py`, `infra/main.tf`, `.env.example`; Test `tests/unit/test_config_and_auth.py`

- [ ] Setting `forwarded_allow_ips: str = "127.0.0.1"`; pass `proxy_headers=True, forwarded_allow_ips=...` to `uvicorn.run`; Terraform env `FORWARDED_ALLOW_IPS="*"`.
- [ ] Test `test_rate_limiter_threadsafe`: 8 threads x 50 calls, limit 100 -> exactly 100 allowed.
- [ ] Implement `threading.Lock` in `RateLimiter`.

### Task 8: Eval measures what it says (+ Ragas on configured provider)

**Files:** Modify `src/askdocs/eval_runner.py`, `src/askdocs/cli.py`; Test `tests/unit/test_eval_cli_tracing.py`, `tests/integration/test_eval_deterministic.py`

- [ ] `StrategySummary` fields: replace `source_recall_at_k` with `retrieval_recall_at_k` (expected source among `RagResult.retrieved`) and `citation_recall` (expected source cited, not refused); add `false_refusal_rate`.
- [ ] Ragas rows: only answerable and non-refused; `retrieved_contexts` = full `retrieved[*].content`.
- [ ] `build_ragas_judge(settings) -> tuple[llm, embeddings]` using `openai.AzureOpenAI` / `openai.OpenAI(base_url=f"{ollama}/v1")` with `ragas.llms.llm_factory` + `ragas.embeddings.base.embedding_factory`; `fake` -> `SystemExit("--ragas needs PROVIDER=azure or ollama")`. Score with `ragas.metrics.collections` `Faithfulness`, `AnswerRelevancy`, `ContextRecall` `.score(...)`, mean per metric.
- [ ] Tests: metric math on a stub retriever; fake provider `--ragas` exits; scoring loop with stub metrics.

### Task 9: Eval through Postgres in CI

**Files:** Create `tests/integration/test_eval_postgres.py`

- [ ] Testcontainers DB (existing conftest fixture), bootstrap + seed corpus with `FakeEmbedder`, run `evaluate_strategy` with the real retrievers for all 3 strategies.
- [ ] Assert: citation validity 1.0, hybrid retrieval recall >= fixed-vector, refusal accuracy >= 0.8, 40 questions.

### Task 10: Docs, Dependabot, final verification

**Files:** Modify `README.md`, `CLAUDE.md`, `docs/adr/0004-*.md`, `.github/dependabot.yml`

- [ ] README: fixed-window limiter, hash per document, tracing/Ollama steps, numbers re-measured through Postgres (from Task 9 output), metric names, threshold tuning as a next step.
- [ ] Dependabot: ignore `python` docker image `version-update:semver-minor` and `semver-major`.
- [ ] Full definition-of-done run + `docker compose up --build --wait` + e2e + gitleaks; commit; push to main; watch CI.

## Deviations during implementation (2026-12-13)
- Rate limiting: instead of uvicorn's `FORWARDED_ALLOW_IPS="*"` (which trusts the left-most, client-supplied `X-Forwarded-For` entry), the app reads the entry `TRUSTED_PROXY_HOPS` from the right (1 on Azure Container Apps) and uvicorn runs with `proxy_headers=False`.
- Error rows: `answer_question` does not write them, because they would roll back with the caller's transaction; the `/ask` route writes ok, refused and error rows in their own transaction.
- Langfuse database: created by a one-shot `langfuse-db` compose service (works on existing volumes) instead of an init SQL script.
- The Postgres eval test lives in `tests/integration/test_eval_deterministic.py` (replacing the in-memory version).
- Added after code review: an ASGI body-size cap (413), API key checked before upload validation, `source_id` length bounded on upload, and Ragas scoring with async clients in one event loop that skips NaN and failed rows.
