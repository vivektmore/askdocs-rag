# 0001. Postgres with pgvector and full-text hybrid search
- Status: Accepted
- Date: 2026-12-12

## Context
Policy Q&A needs both semantic matching (paraphrased resident questions) and exact keyword matching (dollar fees, notice periods, phone numbers, clause terms), while keeping infrastructure simple and low-cost.

## Decision
Use Postgres 16 with `pgvector` (HNSW cosine index) and a persisted generated `tsvector` column (GIN index) merged via Reciprocal Rank Fusion (`k=60`).

## Alternatives considered
- Dedicated vector database (Qdrant, Pinecone, Weaviate): adds a second datastore, sync logic, and operational overhead without benefit at policy-corpus scale.
- Pure vector search only: misses exact numeric/fee lookups and policy identifiers.

## Consequences
One database holds documents, chunks, embeddings, API keys, and the append-only `query_log` with transactional integrity. If the corpus grows into tens of millions of chunks, a dedicated vector index can sit behind the existing `Retriever` Protocol.
