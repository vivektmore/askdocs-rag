# 0003. Dual-mode chunking and content-hash idempotent ingestion
- Status: Accepted
- Date: 2026-12-12

## Context
Comparing chunking strategies live requires both fixed-size and heading-aware chunks to be queryable, and re-ingesting an updated policy must never leave duplicate or stale chunks behind.

## Decision
Store `content_sha256` on `documents` and index both `fixed` and `section` chunks per document in one transaction. Identical hashes short-circuit as `unchanged`; changed hashes atomically delete old chunks and insert new ones.

## Alternatives considered
- Append-only chunk inserts without diffing: causes duplicate/conflicting citations when a policy is edited.
- Re-chunking on the fly per query: adds embedding latency and cost to every request.

## Consequences
Storage roughly doubles (two chunk sets per document), which is negligible for policy corpora, while enabling instant side-by-side strategy comparison and safe repeated `bootstrap` runs.
