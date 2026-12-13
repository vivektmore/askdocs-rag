# AskDocs RAG: review fixes (short design)

- Date: 2026-12-13
- Status: Approved (owner chose "fix all 11 + review")

## Why

A review of the first build found features the README promises that do not work, and evaluation
numbers that are measured differently from how they are labelled. This repo is a public portfolio
piece, so what it claims must be true and runnable from a fresh clone.

## Goals

1. **Langfuse tracing works.** Pin the Python SDK to the v2 line (`langfuse>=2.57,<3`) that the
   code and the compose Langfuse 2.x server both speak. Stop flushing on every request (it blocked
   the request); flush on shutdown. In compose, point the app at `http://langfuse:3000` and give
   Langfuse its own database instead of the app's `public` schema.
2. **Ollama profile works.** Pass `PROVIDER` / `EMBEDDING_DIMENSIONS` from the shell into the
   containers; add a one-shot `ollama-pull` service (profile `ollama`) that pulls both models and
   that `migrate` waits for when the profile is active (`required: false`).
3. **Uploads don't block the server.** `POST /documents/upload` reads at most `MAX_UPLOAD_BYTES + 1`
   bytes and runs auth, parsing and ingestion in the threadpool.
4. **Long headings and titles can't 500 ingestion.** Section paths and titles are truncated to the
   255-char column width.
5. **Rate limiting works behind Azure ingress.** uvicorn honours `X-Forwarded-For` only from
   `FORWARDED_ALLOW_IPS` (default `127.0.0.1`; Terraform sets `*` because the container is only
   reachable through ingress). The limiter gets a lock.
6. **Bad provider responses map to 503**, not 500 (malformed JSON bodies, missing keys). Embedding
   calls are batched (64 texts per request) so large uploads stay within provider limits.
7. **Eval measures what it says.** `answer_question` exposes the retrieved chunks internally; the
   harness reports `retrieval_recall_at_k` (expected source in retrieved top-k) separately from
   `citation_recall` (expected source cited in a non-refused answer). Ragas gets the full retrieved
   chunk texts and scores only non-refused answerable questions.
8. **Ragas judge uses the configured provider.** Use Ragas' collection metrics
   (`Faithfulness`, `AnswerRelevancy`, `ContextRecall`) with `llm_factory`/`embedding_factory` on an
   `openai` client pointed at Azure OpenAI or Ollama's OpenAI-compatible `/v1` endpoint. `fake`
   refuses `--ragas` with a clear message.
9. **Failed queries are logged.** A provider failure writes a `query_log` row with `outcome=error`
   in its own transaction, and the 503 body carries the `request_id`. The LLM call no longer runs
   inside the retrieval transaction.
10. **Eval runs through real Postgres in CI.** A Testcontainers test seeds the corpus and runs the
    40 questions through `VectorRetriever`/`HybridRRFRetriever`, asserting citation validity,
    refusal accuracy and that hybrid beats fixed-vector on retrieval recall.
11. **README and ADRs match the code** (fixed-window limiter, hash per document, numbers re-measured
    through Postgres, tracing/Ollama instructions). Dependabot ignores Python minor/major bumps of
    the base image.

## Non-goals

- Tuning refusal thresholds for Azure/Ollama (needs live models; documented as a follow-up).
- Any deployment or new cloud resources.

## Approaches considered

| | Approach | Verdict |
|---|---|---|
| A | Fix all 11, add Postgres eval test, re-measure README numbers | **Chosen** by owner |
| B | Fix the 6 runtime bugs only | Rejected: leaves misleading eval numbers on a portfolio repo |
| Tracing alt | Move to Langfuse SDK v3+ and self-hosted Langfuse v3 (ClickHouse, Redis, MinIO) | Rejected: four extra services for an optional local profile |

## Left to the builder

Exact batch size, helper names, test shapes; ADR wording.

## Deviations during implementation (2026-12-13)
- Rate limiting: instead of uvicorn's `FORWARDED_ALLOW_IPS="*"` (which trusts the left-most, client-supplied `X-Forwarded-For` entry), the app reads the entry `TRUSTED_PROXY_HOPS` from the right (1 on Azure Container Apps) and uvicorn runs with `proxy_headers=False`.
- Error rows: `answer_question` does not write them, because they would roll back with the caller's transaction; the `/ask` route writes ok, refused and error rows in their own transaction.
- Langfuse database: created by a one-shot `langfuse-db` compose service (works on existing volumes) instead of an init SQL script.
- The Postgres eval test lives in `tests/integration/test_eval_deterministic.py` (replacing the in-memory version).
- Added after code review: an ASGI body-size cap (413), API key checked before upload validation, `source_id` length bounded on upload, and Ragas scoring with async clients in one event loop that skips NaN and failed rows.

## Whole-repo code review follow-up (2026-12-13)
A second code review covered the whole repository. Fixed:
- Prompt fence: `<source>`/`</source>` tags inside document text are escaped (other text is left as is so quoted answers stay readable) and attribute values are HTML-escaped; the fake model reads the last `Question:` line.
- Eval: "valid citation rate" (always 100%) replaced by the invalid-citation rate, measured on the model's raw citations.
- PDFs: encrypted or damaged files return `422`, not `500`.
- GitHub Actions pinned to commit SHAs; Deploy runs the CI workflow first.
- Smaller items: empty cited answers refused; provider retries bounded by total time (`LLM_TOTAL_BUDGET_SECONDS`); 503 bodies no longer echo provider detail; concurrent first uploads give `409`; `EMBEDDING_DIMENSIONS` capped at 2000 (HNSW limit); JSON ingest checks the key before validating the body; the CLI validates `source_id`; Terraform rejects a missing Azure OpenAI endpoint at plan time; e2e test uses `ASKDOCS_URL` and covers authenticated ingest and delete; README gains API and complete deploy sections.

Checked and left as is: the filtered vector query was flagged as able to return too few rows through the HNSW index, but its `id` tiebreak makes it an exact scan (verified with EXPLAIN), so it can't; a comment explains the trade-off.

Not changed, by choice: tracing spans beyond one generation span, image digest pinning and container read-only hardening, and a committed `.terraform.lock.hcl` (needs `terraform init` with registry access).
