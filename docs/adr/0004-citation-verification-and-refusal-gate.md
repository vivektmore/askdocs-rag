# 0004. Relevance gate and post-generation citation verification
- Status: Accepted
- Date: 2026-12-12

## Context
Answering out-of-scope policy questions from model memory or fabricating source citations creates legal and operational risk for property management staff.

## Decision
Enforce a two-stage guardrail in pure functions (`scoring.py`): (1) a pre-LLM relevance floor that skips generation and refuses weak matches, and (2) post-LLM citation verification that strips unknown chunk IDs and converts uncited answers into refusals.

## Alternatives considered
- Relying on system prompt instructions alone: models still occasionally hallucinate answers or cite invalid IDs under edge-case phrasing.
- Adding a second LLM verification call on every request: doubles latency and cost.

## Consequences
Out-of-scope queries return fast refusals at $0 generation cost, and every returned citation maps deterministically to a real retrieved chunk. Thresholds (`MIN_VECTOR_SIMILARITY`, `MIN_HYBRID_VECTOR_FLOOR`) are configurable per corpus.
