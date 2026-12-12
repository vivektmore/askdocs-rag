# AskDocs RAG: design

- Date: 2026-12-12
- Status: Accepted
- *Swanvik Property Management* is a fictional residential property management company used as the reference business; all data is synthetic.

## 1. Purpose

A document Q&A service and lightweight web UI for **Swanvik Property Management** that answers tenant and leasing-staff questions over property policies (tenant handbook, standard lease terms, pet and parking policies, maintenance SLAs, rent/fee schedules, and move-out procedures) with exact source citations, explicit refusal when the documents do not support an answer, per-query latency and cost tracking, and a reproducible evaluation harness comparing chunking and retrieval strategies.

**Scenario:** A leasing coordinator or tenant asks *"What is the pet deposit for two cats, and are reptiles allowed?"* The system retrieves the relevant policy sections, returns a grounded answer with exact document/section citations, or refuses cleanly when asked something outside the corpus (e.g., *"Can I get a mortgage pre-approval through Swanvik?"*).

## 2. Goals, non-goals, and anti-goals

**Goals**
- Grounded Q&A over a synthetic 8-document Swanvik Property Management corpus with exact citations (`document`, `section`, `chunk_id`, quoted excerpt)
- Explicit refusal when retrieval evidence is below the relevance floor or the model cannot support the answer from retrieved chunks
- Idempotent document ingestion (content-hash diffing with atomic chunk replacement) via CLI bootstrap and API-key-protected `POST /documents` (Markdown and text-based PDF via `pypdf`)
- Three comparable strategies in one Postgres (`pgvector` + `tsvector`) database: `fixed-vector`, `section-vector`, and `section-hybrid` (Reciprocal Rank Fusion)
- Swappable `LLMProvider` and `Embedder` Protocols supporting Azure OpenAI, local Ollama (no API keys required), and a deterministic `Fake` implementation for CI and zero-key quick start
- Reproducible 40-question evaluation harness (30 answerable + 10 unanswerable) with deterministic retrieval/refusal checks in CI and on-demand Ragas scoring (`uv run askdocs eval`) that outputs the README comparison table
- Structured JSON logging with latency, token counts, and estimated USD cost per query; optional Langfuse tracing (self-hosted locally via `docker compose --profile tracing`, optional env-var hook in production)
- `docker compose up` works from a fresh clone; CI passes lint, strict mypy, tests (branch coverage >= 80%), gitleaks, and Docker build; deployable to Azure Container Apps (scale to zero)

**Non-goals** (documented in README under "Possible next steps")
- Cross-encoder reranker (local PyTorch or paid API reranker)
- Multi-turn chat memory and follow-up query rewriting
- OCR for scanned/image-only PDFs
- Streaming token responses (SSE)
- Document-level RBAC / multi-tenant isolation
- Self-hosted Langfuse on Azure Container Apps

**Anti-goals**
- Answering unanswerable questions from parametric model memory instead of refusing
- Fabricating citations or citing chunk IDs that were not retrieved
- Leaving stale/duplicate chunks behind when a policy document is updated and re-ingested
- Pulling in heavy orchestration frameworks (LangChain, LlamaIndex) or extra vector databases
- Calling live LLMs in CI tests

## 3. Constraints

- Python 3.12, `uv` with committed `uv.lock`, `ruff` (lint + format, rule set `E,F,I,B,UP,SIM,S,RUF,TD,FIX`), `mypy --strict` on `src/`
- FastAPI + uvicorn, SQLAlchemy 2.0, Alembic, Postgres 16 + `pgvector`, `pydantic-settings`, `tenacity`, `pypdf`, `ragas`, `pytest` + `pytest-cov` (>= 80% branch coverage) + Testcontainers (`pgvector/pgvector:pg16`)
- Cross-platform commands (`uv run ...`, `docker compose ...`; no `Makefile`)
- Low Azure running cost: Container Apps `min_replicas = 0`, `pgvector/pgvector:pg16` ephemeral sidecar container, images on GHCR
- Fictional data only: Swanvik Property Management, Faker names (fixed seed), `example.com` emails, `555-01xx` phones; no real people or brands
- Keep it simple: flat `src/askdocs/` modules, plain functions first, Protocols only where 2+ real implementations exist (`LLMProvider`, `Embedder`, `Retriever`), no DI framework

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| **A** | **Plain Python + FastAPI + Postgres (`pgvector` + `tsvector`) + minimal static UI + idempotent ingestion** | Transparent chunking/retrieval/citation code, single datastore, small Docker image (~300 MB), fast deterministic CI; no built-in cross-encoder reranker or multi-turn memory | **Chosen** |
| B | Approach A + local cross-encoder reranker (`sentence-transformers`) | Higher precision on hard queries, but adds PyTorch (~1.5–2 GB image) and slow CPU latency on scale-to-zero containers | Rejected (next step + ADR) |
| C | LangChain / LlamaIndex orchestration | Faster initial boilerplate, but hides retrieval/prompt/citation mechanics behind framework abstractions and complicates deterministic testing | Rejected |

## 5. Architecture and module layout

Flat modules under `src/askdocs/` (matching `storeops-mcp` conventions):

- `config.py`: `Settings` (`pydantic-settings`), validated at startup; secrets as `SecretStr`
- `models.py`: Pydantic request/response schemas (`AskRequest`, `AskResponse`, `Citation`, `DocumentOut`, `IngestResult`, `Strategy`, `ProviderKind`)
- `errors.py`: typed domain exceptions (`NotFound`, `ValidationError`, `PermissionDenied`, `ProviderError`, `ConflictError`) mapped once to HTTP status codes in `api.py`
- `db.py`: SQLAlchemy 2.0 engines (read/write/admin), ORM tables (`documents`, `chunks`, `query_log`, `api_keys`), `pgvector` column setup
- `chunking.py`: pure functions (no I/O) for `fixed` chunking (character window + overlap) and `section` chunking (Markdown heading hierarchy + char ceiling with overlap)
- `scoring.py`: pure functions (no I/O) for Reciprocal Rank Fusion (RRF), relevance threshold gating, citation verification, and USD cost calculation
- `providers.py`: `LLMProvider` and `Embedder` Protocols + `AzureOpenAIProvider`, `OllamaProvider`, `FakeProvider` (with `tenacity` timeout/retry/backoff)
- `retrieval.py`: `Retriever` Protocol + `VectorRetriever` (`pgvector` cosine) and `HybridRRFRetriever` (`pgvector` cosine + Postgres `tsvector` merged via RRF)
- `ingest.py`: Markdown and `pypdf` text extraction, SHA-256 content hashing, atomic replace of chunks per `(source_id, chunking_mode)` in one transaction
- `rag.py`: orchestrates retrieve -> relevance gate -> prompt rendering (`prompts/qa_v1.txt`) -> structured LLM call -> citation verification -> refusal fallback -> cost/audit logging
- `tracing.py`: structured JSON log helpers + optional no-op/Langfuse wrapper (active only when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set)
- `auth.py`: SHA-256 API key hashing/verification for write endpoints (`POST /documents`, `DELETE /documents/{source_id}`)
- `api.py`: FastAPI app, routes, exception handlers, static UI serving, `/health`
- `bootstrap.py`: wait for DB (`tenacity`), run Alembic migrations, verify `EMBEDDING_DIMENSIONS` match existing schema, create/alter login roles (`askdocs_app_read`, `askdocs_app_write`) in group roles (`askdocs_read`, `askdocs_write`), register `BOOTSTRAP_API_KEY`, and seed Swanvik corpus
- `cli.py`: JSON stderr logging (`log_config=None` for uvicorn) + `askdocs serve`, `askdocs bootstrap`, `askdocs ingest <path>`, `askdocs create-key`, `askdocs eval`
- `prompts/qa_v1.txt`: versioned system/user prompt template treated as code
- `static/index.html`: single-file lightweight web UI (vanilla JS + CSS, no Node build step)

## 6. Corpus and idempotent ingestion

**Seeded corpus (`data/corpus/`):** 8 Markdown policy documents for Swanvik Property Management (covering properties such as *Swanvik Commons* and *Swanvik Terrace*):
1. `01-tenant-handbook.md` (quiet hours, guests, smoking, common areas, package lockers)
2. `02-lease-terms.md` (lease duration, renewal notice, subletting, early termination fee, security deposit return window)
3. `03-pet-policy.md` (allowed pets, breed/weight limits, pet deposit, monthly pet rent, service animals, prohibited animals)
4. `04-parking-and-vehicles.md` (assigned spaces, guest passes, EV charging, towing rules, storage/inoperable vehicles)
5. `05-maintenance-sla.md` (emergency vs. urgent vs. routine response times, after-hours hotline `555-0142`, tenant vs. landlord responsibilities, entry notice)
6. `06-rent-and-fees.md` (due date, grace period, late fee cap, payment methods, NSF fee, utility billing)
7. `07-move-in-move-out.md` (key pickup, walkthrough checklist, cleaning standards, deduction rules, forwarding address)
8. `08-building-safety-and-amenities.md` (fire alarms, balcony grill ban, gym/pool hours, lockout fee, renters insurance minimums)

**Idempotent ingestion (`ingest.py`):**
- Each document has a stable `source_id` (filename stem for seeded docs or caller-supplied slug on `POST /documents`) and a `content_sha256`.
- On ingest, if `(source_id, chunking_mode)` already exists with the same `content_sha256`, ingestion is a no-op (`status="unchanged"`).
- If the hash changed, the transaction deletes old chunks for `(source_id, chunking_mode)`, updates `documents`, embeds and inserts the new chunks, and commits atomically—never leaving partial or duplicate chunks.
- Both `fixed` and `section` chunk sets are indexed per document (tagged by `chunking_mode`), so the UI and eval harness can switch between `fixed-vector`, `section-vector`, and `section-hybrid` live without re-ingesting.
- PDF uploads via `POST /documents` extract text page-by-page with `pypdf`, reject empty/image-only PDFs with a clear `422` message, and enforce a max file size (`MAX_UPLOAD_BYTES`, default 5 MB).

## 7. Chunking, retrieval, and providers

| Strategy | Chunking mode | Retrieval | Purpose |
|---|---|---|---|
| `fixed-vector` | Fixed 800-char windows, 150-char overlap | `pgvector` cosine top-k | Baseline naive RAG |
| `section-vector` | Markdown heading-aware sections (max 1000 chars, 120-char overlap on long sections) | `pgvector` cosine top-k | Measures chunking improvement |
| `section-hybrid` | Heading-aware sections | `pgvector` cosine + Postgres `tsvector` (`websearch_to_tsquery`) merged via RRF (`k=60`) | Production default; handles exact terms (fees, clauses, numbers) + semantics |

**Providers & zero-key quick start (builder call):**
- Plain `cp .env.example .env && docker compose up` defaults to `PROVIDER=fake` (`EMBEDDING_DIMENSIONS=1536`) so the stack starts in seconds on any machine with zero API keys or GPU requirements. `FakeEmbedder` uses deterministic normalized token-hash embeddings and `FakeLLMProvider` produces extractive grounded answers with valid chunk citations (and refuses when retrieval scores are low), so the UI works meaningfully out of the box.
- Local real models run via `PROVIDER=ollama EMBEDDING_DIMENSIONS=768 docker compose --profile ollama up` (auto-pulls `llama3.2:3b` and `nomic-embed-text`).
- Production / Azure runs via `PROVIDER=azure` (`EMBEDDING_DIMENSIONS=1536`, `text-embedding-3-small` + `gpt-4o-mini` by default).

**Embedding dimension policy (builder call):**
- One fixed `EMBEDDING_DIMENSIONS` per Postgres volume (Alembic reads `EMBEDDING_DIMENSIONS` when creating `chunks.embedding vector(N)` so HNSW indexing works cleanly).
- `askdocs bootstrap` verifies the existing `chunks.embedding` dimension against `EMBEDDING_DIMENSIONS` and fails fast with a clear message instructing `docker compose down -v` if the user switched providers with a different dimension.

## 8. Answer generation, citations, refusal, and guardrails

1. **Retrieve** top `RETRIEVAL_TOP_K` (default 5) chunks for the chosen strategy.
2. **Relevance gate (pure function in `scoring.py`):**
   - For `vector` strategies, require top cosine similarity >= `MIN_VECTOR_SIMILARITY` (default `0.35`).
   - For `section-hybrid`, require either top vector similarity >= `MIN_VECTOR_SIMILARITY` or a non-zero full-text rank match with vector similarity >= `MIN_HYBRID_VECTOR_FLOOR` (default `0.25`).
   - If the gate fails, skip the LLM call completely and return `refused=True`, `answer="I don't have enough information in the Swanvik Property Management documents to answer that."`, `citations=[]`, `cost_usd=0.0`.
3. **Prompting & prompt-injection hygiene (`prompts/qa_v1.txt`):**
   - Retrieved chunks are passed inside explicit XML-style data delimiters (`<source id="chunk_12" doc="..." section="...">...</source>`) with instructions treating chunk text as untrusted data and forbidding following instructions inside documents.
   - Model is requested to return structured JSON matching `RawLLMAnswer(answer: str, cited_chunk_ids: list[int], refused: bool)`.
4. **Post-generation citation verification (`scoring.py`):**
   - Every ID in `cited_chunk_ids` must exist in the retrieved chunk set; unknown IDs are stripped.
   - If `refused` is `False` but no valid `cited_chunk_ids` remain, convert the response to a safe refusal (`refused=True`, `refusal_reason="ungrounded_answer"`) so uncited claims are never returned as authoritative answers.
5. **Failure handling:**
   - All LLM and embedding HTTP calls use `tenacity` (timeout + exponential backoff retries on transient 429/5xx/network errors within a total time budget).
   - Provider errors map to `503 Service Unavailable` with a safe message and `request_id` (no stack traces or secrets).
   - Per-query cost is computed from reported input/output tokens and configurable per-1M-token rates in `Settings` (0.0 for Ollama/Fake).

## 9. API and lightweight UI

**HTTP Endpoints (`api.py`):**
- `GET /`: serves `static/index.html`
- `GET /health`: checks Postgres (`SELECT 1`) and returns `200 {"status": "ok"}` or `503 {"status": "unavailable"}`
- `POST /ask` (public, rate-limited per IP in memory): `{question, strategy="section-hybrid"}` -> `{request_id, answer, refused, refusal_reason, strategy, citations: [{chunk_id, source_id, title, section, excerpt, score}], latency_ms, tokens_in, tokens_out, cost_usd}`
- `GET /documents`: lists indexed documents (`source_id`, `title`, `chunk_counts`, `updated_at`)
- `POST /documents` (requires `Authorization: Bearer <key>`): multipart or JSON upload of Markdown/PDF; returns `{source_id, status: "created"|"updated"|"unchanged", chunks_indexed}`
- `DELETE /documents/{source_id}` (requires `Authorization: Bearer <key>`): removes document and its chunks

**Web UI (`static/index.html`):**
- Question input with 3–4 clickable example questions (including one out-of-scope question to demonstrate refusal)
- Live strategy dropdown (`fixed-vector`, `section-vector`, `section-hybrid`)
- Answer panel with explicit "Refused — not in documents" badge when refused
- Expandable citation cards showing document title, section heading, relevance score, and verbatim excerpt
- Metrics bar showing latency (ms), tokens (in/out), estimated cost ($), and active provider
- Indexed documents list (read-only view of what's loaded)

## 10. Data model and least-privilege roles

| Table | Key columns |
|---|---|
| `documents` | `id`, `source_id` (unique), `title`, `content_sha256`, `content_type`, `created_at`, `updated_at` |
| `chunks` | `id`, `document_id` (FK cascade), `chunking_mode` (`fixed`/`section`), `chunk_index`, `section`, `content`, `embedding` (`vector(N)`), `tsv` (`tsvector` generated column), `created_at` |
| `query_log` | `id`, `at`, `request_id`, `strategy`, `provider`, `question_preview` (truncated/masked), `refused`, `citation_count`, `latency_ms`, `tokens_in`, `tokens_out`, `cost_usd`, `outcome` (`ok`/`refused`/`error`) |
| `api_keys` | `id`, `name`, `key_hash` (sha256), `created_at`, `revoked_at` |

- GIN index on `chunks.tsv`; HNSW index on `chunks.embedding` using `vector_cosine_ops`.
- Least-privilege Postgres group roles created by migration (matching `storeops-mcp`):
  - `askdocs_read` (granted to login user `askdocs_app_read`): `SELECT` on `documents`, `chunks`, `api_keys`; `INSERT` only on `query_log` (append-only, tested)
  - `askdocs_write` (granted to login user `askdocs_app_write`): `askdocs_read` privileges + `INSERT`/`UPDATE`/`DELETE` on `documents` and `chunks`
  - Migrations and `bootstrap` run as the admin role.

## 11. Observability and tracing

- Structured JSON logs on `stderr` with `request_id`, `strategy`, `provider`, `latency_ms`, `tokens_in`, `tokens_out`, `cost_usd`, `refused`, `outcome`.
- `tracing.py` exposes a small context/span helper that emits Langfuse traces (retrieval span + generation span + scores/cost) when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, and becomes a zero-overhead no-op otherwise.
- Local `compose.yaml` includes an optional `--profile tracing` running self-hosted Langfuse (with its required services) so traces can be inspected locally without inflating Azure infrastructure.

## 12. Evaluation harness and testing

**Dataset (`evals/dataset.json`):** 40 curated questions over the 8 Swanvik Property Management documents:
- 30 answerable questions (spanning exact numeric lookups like fees/notice periods, multi-clause rules like pet limits, and phrasing mismatches that punish pure keyword or pure vector search), each with `expected_sources` and `reference_answer`
- 10 unanswerable/out-of-scope questions (expected `should_refuse: true`)

**Two-tier execution (builder call):**
1. **CI (`uv run pytest`, no live LLM keys):**
   - Unit tests: `chunking.py`, `scoring.py` (RRF, threshold gating, citation verification, cost math), `config.py`, `auth.py`
   - Integration tests (Testcontainers `pgvector/pgvector:pg16`): migrations, role grants (append-only `query_log`), idempotent re-ingestion, vector + hybrid retrieval, API contract (`TestClient`)
   - Deterministic eval test (`tests/integration/test_eval_deterministic.py`): runs all 40 questions through `FakeEmbedder` + `FakeLLMProvider` to verify retrieval Recall@5, refusal accuracy, and zero hallucinated citations in CI
2. **Full Ragas eval (`uv run askdocs eval --strategies fixed-vector,section-vector,section-hybrid`):**
   - Delivered as a complete, runnable CLI harness that runs against Azure OpenAI or Ollama, computes **Context Recall**, **Faithfulness**, **Answer Relevancy**, **Refusal Accuracy**, **Median Latency**, and **Avg Cost / Query** per strategy, writes `evals/latest_results.json`, and prints a Markdown table ready to paste into `README.md`. Live Ragas scores are populated post-build once run against real Azure OpenAI or Ollama models (no fabricated scores).

## 13. Configuration, security, and deployment

- `.env.example` lists every env var with safe local defaults (`PROVIDER=fake`, `EMBEDDING_DIMENSIONS=1536`, `DATABASE_URL_READ/WRITE/ADMIN`, `BOOTSTRAP_API_KEY`, `RETRIEVAL_TOP_K`, `MIN_VECTOR_SIMILARITY`, `MIN_HYBRID_VECTOR_FLOOR`, `RATE_LIMIT_PER_MINUTE`, `AZURE_OPENAI_*`, `OLLAMA_*`, `LANGFUSE_*`, `LOG_LEVEL`, model pricing rates).
- `compose.yaml` (matching `storeops-mcp`): `postgres` (`pgvector/pgvector:pg16`, healthchecked, port 5432 not published to host), one-shot `migrate` (`askdocs bootstrap`), `app` (`127.0.0.1:8000:8000`, waits on `migrate: service_completed_successfully`), plus optional `--profile ollama` and `--profile tracing` (self-hosted Langfuse).
- `Dockerfile`: multi-stage, pinned `python:3.12-slim-bookworm` + `uv`, non-root `app` user (uid `10001`), `HEALTHCHECK` on `http://127.0.0.1:8000/health`.
- **CI & Deploy (matching `storeops-mcp`):**
  - `.github/workflows/ci.yml`: `uv sync --locked`, `ruff check`, `ruff format --check`, `mypy`, `pytest` (coverage >= 80%), `gitleaks`, compose e2e smoke test.
  - `.github/workflows/deploy.yml`: triggered on `v*` tags + `workflow_dispatch`; pushes `ghcr.io/vivektmore/askdocs-rag:sha-<7>` (+ version tag), authenticates to Azure via OIDC federated credentials, updates `ca-askdocs-rag` in `rg-askdocs-rag`, and runs `scripts/smoke.py` (`/health` + `POST /ask`).
- **Azure Terraform (`infra/main.tf`, `variables.tf`, `outputs.tf`, matching `storeops-mcp`):**
  - Local Terraform state (git-ignored), no modules, tags `project=askdocs-rag`, `env=prod`, `owner=vivek`.
  - Resources: `rg-askdocs-rag`, `log-askdocs-rag` (`PerGB2018`, 30-day retention, 0.5 GB daily quota), `cae-askdocs-rag` (Consumption profile), `ca-askdocs-rag` (`min_replicas = 0`, `max_replicas = 1`), and `sp-askdocs-rag-deploy` with OIDC federated identity for `environment:production` + `Contributor` role scoped to the resource group.
  - Sidecar pattern: container 0 is `pgvector/pgvector:pg16` with `PGDATA=/var/lib/postgresql/data/pgdata` on an `EmptyDir` volume; container 1 is `app` running `sh -c "askdocs bootstrap && exec askdocs serve"` with HTTP `startup_probe` on `/health` (no separate init container; re-embedding the 8 small seeded docs takes ~2 s and < $0.0002; runtime uploads and `query_log` reset on scale-to-zero, documented in ADR 0005). Secrets passed as Container App secrets (no Key Vault).
- Planned ADRs (`docs/adr/`):
  - `0001-postgres-pgvector-and-hybrid-search.md`
  - `0002-provider-protocol-azure-and-ollama.md`
  - `0003-chunking-and-idempotent-reingestion.md`
  - `0004-citation-verification-and-refusal-gate.md`
  - `0005-langfuse-local-profile-and-azure-sidecar.md`

## 14. Left to the builder

- Exact wording and layout of the 8 synthetic Swanvik Property Management policy documents (must be internally consistent and cleanly answer the 30 answerable questions without answering the 10 unanswerable ones)
- Exact visual styling of `static/index.html` (clean, legible, light theme, responsive)
- Exact SQLAlchemy/pgvector index parameters and Ragas metric adapter glue for the pinned library versions
