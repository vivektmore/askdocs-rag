# AskDocs RAG: implementation plan

- Date: 2026-12-12
- Spec: `docs/specs/2026-12-12-askdocs-rag-design.md`

## Tasks

1. **Project scaffolding & tooling:** `pyproject.toml`, `.python-version`, `Dockerfile`, `compose.yaml`, `.env.example`, `.pre-commit-config.yaml`, `.gitleaks.toml`, `alembic.ini`, `CLAUDE.md`, `LICENSE`.
2. **Synthetic corpus & eval dataset:** 8 Swanvik Property Management policy documents under `data/corpus/` and 40 curated evaluation questions (30 answerable + 10 unanswerable) under `evals/dataset.json`.
3. **Pure core modules (`config.py`, `models.py`, `errors.py`, `chunking.py`, `scoring.py`):** Settings validation, Pydantic schemas, typed exceptions, fixed & section chunking, RRF fusion, relevance gating, citation verification, and cost calculation + unit tests.
4. **Database & migrations (`db.py`, `migrations/versions/0001_initial.py`, `bootstrap.py`):** `pgvector` extension, `documents`, `chunks` (with `vector(N)` and generated `tsvector`), append-only `query_log`, `api_keys`, least-privilege `askdocs_read` and `askdocs_write` group roles + login role setup.
5. **Providers, retrieval & ingestion (`providers.py`, `retrieval.py`, `ingest.py`, `auth.py`, `tracing.py`):** `LLMProvider`, `Embedder`, and `Retriever` Protocols; Azure OpenAI, Ollama, and Fake implementations with `tenacity` retries; Markdown + PDF idempotent content-hash ingestion; SHA-256 API keys and rate limiting; JSON logging + optional Langfuse hook.
6. **RAG pipeline, API & UI (`prompts/qa_v1.txt`, `rag.py`, `api.py`, `static/index.html`, `cli.py`, `eval_runner.py`):** End-to-end grounded Q&A pipeline, FastAPI endpoints, lightweight UI with live strategy switching and citation cards, CLI commands, and deterministic + Ragas evaluation runner.
7. **DevOps, ADRs & documentation:** `ci.yml`, `deploy.yml`, `dependabot.yml`, `scripts/smoke.py`, minimal Terraform (`infra/`), 5 ADRs (`docs/adr/`), and `README.md`.
8. **Verification:** `uv sync`, `ruff check`, `ruff format --check`, `mypy --strict`, `pytest` with >= 80% branch coverage.
