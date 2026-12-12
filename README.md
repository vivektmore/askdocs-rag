# AskDocs RAG

[![CI](https://github.com/vivektmore/askdocs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/vivektmore/askdocs-rag/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Grounded document Q&A over property management policies with exact chunk citations, explicit refusal on unsupported questions, hybrid `pgvector` + full-text retrieval, and a 40-question evaluation harness.

*Swanvik Property Management is a fictional residential property management company used as the reference business; all data is synthetic.*

## What it does

- **Grounded answers with verifiable citations:** Every answer cites the exact `document`, `section`, `chunk_id`, and verbatim excerpt retrieved from Postgres. Post-generation verification strips invented chunk IDs and converts uncited claims into an explicit refusal.
- **Explicit refusal when evidence is missing:** Queries below the retrieval relevance floor skip the LLM call completely (`cost_usd = 0.0`) and return a structured refusal instead of guessing from parametric memory.
- **Three comparable retrieval strategies in one database:** Switch live between `fixed-vector`, `section-vector`, and `section-hybrid` (`pgvector` cosine similarity + Postgres `tsvector` merged via Reciprocal Rank Fusion, `k = 60`).
- **Idempotent document ingestion:** Content-hash (`SHA-256`) diffing skips unchanged files and atomically replaces chunks in one transaction when a Markdown or text-based PDF document changes.
- **Swappable model providers:** Clean `LLMProvider` and `Embedder` protocols support Azure OpenAI, local Ollama (no API keys required), and a deterministic `fake` provider for instant local startup and CI.
- **Least-privilege Postgres roles & observability:** Read/write/admin role separation, append-only `query_log`, structured JSON logs with latency/tokens/USD cost, and optional self-hosted Langfuse tracing via `--profile tracing`.

## Architecture

```mermaid
flowchart LR
    UI["Web UI / HTTP Client"] --> API["FastAPI (api.py)"]
    API -->|"POST /ask"| RAG["RAG Pipeline (rag.py)"]
    API -->|"POST / DELETE /documents\n(Bearer API key)"| ING["Idempotent Ingest (ingest.py)"]
    RAG --> RET["Retriever\n(fixed-vector | section-vector | section-hybrid)"]
    RET --> PG[("Postgres 16\npgvector HNSW + tsvector GIN")]
    ING --> PG
    RAG --> GATE["Relevance Gate & Citation Verifier (scoring.py)"]
    GATE --> PROV["LLMProvider & Embedder\n(Azure OpenAI | Ollama | Fake)"]
    RAG --> TRACE["JSON Logs + Optional Langfuse (tracing.py)"]
    RAG --> LOG[("query_log\n(append-only)")]
```

## Quick start

Requires Docker with Compose v2. Zero API keys needed — defaults to the deterministic `fake` provider so the full stack boots in seconds:

```bash
cp .env.example .env
docker compose up --build
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to ask questions, switch retrieval strategies, and inspect citations.

### Optional profiles

- **Local Ollama models (no API keys):**
  ```bash
  PROVIDER=ollama EMBEDDING_DIMENSIONS=768 docker compose --profile ollama up --build
  ```
- **Local Langfuse tracing UI (`http://127.0.0.1:3000`):**
  ```bash
  docker compose --profile tracing up --build
  ```
- **Local development & verification (`uv`):**
  ```bash
  uv sync
  uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
  ```

## What breaks & how it's handled

| Failure mode | Detection | System behavior |
|---|---|---|
| Question outside the corpus | Retrieval score below `MIN_VECTOR_SIMILARITY` / `MIN_HYBRID_VECTOR_FLOOR` | Skips LLM call, returns `refused: true`, `citations: []`, `cost_usd: 0.0` |
| Model hallucinates or omits citations | Post-generation `verify_citations()` against retrieved chunk IDs | Strips invalid IDs; converts uncited answers to `refused: true` (`ungrounded_answer`) |
| Prompt injection inside a document | Chunks wrapped in `<source>` data delimiters with untrusted-data system rule | Instructions inside policy text are treated as data, not commands |
| Re-ingesting an updated policy doc | `SHA-256` content hash comparison per `(source_id, chunking_mode)` | Unchanged files are skipped; changed files replace chunks atomically in one transaction |
| Scanned / image-only or oversized PDF | `pypdf` empty text check and `MAX_UPLOAD_BYTES` limit | Rejected cleanly with `422 Unprocessable Entity` and descriptive error |
| Embedding dimension mismatch across providers | `askdocs bootstrap` inspects `pg_attribute` vector dimension | Fails fast with exact current vs. configured dimensions and recovery steps |
| Upstream LLM / embedding 429 or timeout | `tenacity` bounded retry with exponential backoff | Retries transient errors within budget; maps persistent failures to `503` with `request_id` |
| Public `/ask` abuse | In-memory sliding-window per-IP rate limiter (`RATE_LIMIT_PER_MINUTE`) | Returns `429 Too Many Requests` without hitting upstream providers |

## Numbers

Measured on `2026-12-12` in CI/local verification (deterministic `fake` provider over all 40 questions in `evals/dataset.json` — 30 answerable, 10 unanswerable):

- **Automated test suite:** 36 unit & contract tests passing offline (+ 2 Testcontainers Postgres integration tests and 1 compose e2e smoke test = 39 total)
- **Branch coverage (`src/askdocs`):** 92.5% (enforced floor: 80%)

### Retrieval & refusal evaluation (`evals/dataset.json`, 40 questions, `PROVIDER=fake`)

| Strategy | Source Recall@5 | Refusal Accuracy | Valid Citation Rate | Median Latency (ms) | Avg Cost / Query (USD) |
|---|---|---|---|---|---|
| `fixed-vector` | 50.0% | 100.0% | 100.0% | 4.7 | `$0.0000` |
| `section-vector` | 53.3% | 90.0% | 100.0% | 8.6 | `$0.0000` |
| `section-hybrid` | 70.0% | 90.0% | 100.0% | 12.8 | `$0.0000` |

To compute full LLM-judge Ragas metrics (**Context Recall**, **Faithfulness**, **Answer Relevancy**) against Azure OpenAI or Ollama and write `evals/latest_results.json`:

```bash
uv sync --extra eval
uv run askdocs eval --strategies fixed-vector,section-vector,section-hybrid --ragas
```

## Tech stack

- **API & Runtime:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`
- **Data & Search:** PostgreSQL 16, `pgvector` (HNSW cosine index), Postgres `tsvector` (GIN index), SQLAlchemy 2.0, Alembic
- **LLM & Ingestion:** `httpx`, `tenacity`, `pypdf`, Azure OpenAI / Ollama / Fake protocols
- **Evaluation & Tracing:** Custom deterministic harness, optional Ragas (`--extra eval`), structured JSON logging, optional Langfuse
- **Quality & Infra:** `uv` (`uv.lock`), `ruff`, `mypy --strict`, `pytest` + `pytest-cov` + Testcontainers, `gitleaks`, Docker, GitHub Actions, Terraform (Azure Container Apps)

## Project structure

```text
askdocs-rag/
├── data/corpus/               # 8 synthetic Swanvik Property Management policy docs
├── docs/
│   ├── adr/                   # 5 Architecture Decision Records
│   ├── plans/                 # Implementation plan
│   └── specs/                 # Accepted design specification
├── evals/dataset.json         # 40 curated Q&A pairs (30 answerable, 10 unanswerable)
├── infra/                     # Terraform for Azure Container Apps (scale to zero)
├── migrations/                # Alembic schema + pgvector/tsvector + Postgres roles
├── scripts/smoke.py           # Post-deploy /health and /ask smoke check
├── src/askdocs/               # Flat application package (config, chunking, scoring, rag, api, cli)
├── tests/
│   ├── unit/                  # Pure logic, providers, auth, pipeline, CLI tests
│   ├── integration/           # API contract, 40-question eval, Testcontainers Postgres grants
│   └── e2e/                   # Live docker compose smoke tests
├── compose.yaml               # Postgres + migrate + app (+ optional ollama & tracing profiles)
├── Dockerfile                 # Multi-stage non-root Python 3.12 image
└── pyproject.toml             # uv, ruff, mypy --strict, pytest-cov configuration
```

## Design decisions

- [ADR 0001 — Postgres `pgvector` and hybrid RRF search](docs/adr/0001-postgres-pgvector-and-hybrid-search.md)
- [ADR 0002 — Swappable `LLMProvider` and `Embedder` protocols (Azure OpenAI, Ollama, Fake)](docs/adr/0002-provider-protocol-azure-and-ollama.md)
- [ADR 0003 — Section-aware chunking and idempotent SHA-256 re-ingestion](docs/adr/0003-chunking-and-idempotent-reingestion.md)
- [ADR 0004 — Relevance threshold gate and post-generation citation verification](docs/adr/0004-citation-verification-and-refusal-gate.md)
- [ADR 0005 — Self-hosted Langfuse local profile and lean Azure Container Apps sidecar](docs/adr/0005-langfuse-local-profile-and-azure-sidecar.md)

## Deploy to Azure

Provision the scale-to-zero Azure Container App (`ca-askdocs-rag` in `rg-askdocs-rag`) and OIDC GitHub Actions identity with Terraform:

```bash
cd infra
terraform init
terraform apply -var="github_repo=vivektmore/askdocs-rag"
```

Push a version tag (`git tag v0.1.0 && git push --tags`) or trigger **Deploy** manually in GitHub Actions to build and publish `ghcr.io/vivektmore/askdocs-rag`, roll out a new Container App revision, and verify `/health` and `/ask` via `scripts/smoke.py`.

## Possible next steps

- Cross-encoder reranker over top-20 hybrid candidates for higher precision on dense multi-clause policies
- Multi-turn conversation memory with standalone follow-up query rewriting
- OCR pipeline for scanned/image-only PDF leases and addenda
- Server-Sent Events (SSE) token streaming in `/ask` and the web UI
- Document-level RBAC / multi-tenant property isolation

## Hire me

If you're looking for an engineer to build reliable, testable AI systems and backend services:

- LinkedIn: [linkedin.com/in/vivektmore](https://www.linkedin.com/in/vivektmore/)
- Email: [vivektmore@gmail.com](mailto:vivektmore@gmail.com)
