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

## Update 2026-12-13
The eval harness now reports retrieval recall (expected document in the top-k chunks) separately from citation recall (answered with a citation to an expected document) and the false-refusal rate, so the cost of the gate is visible. Measured through Postgres with the `fake` provider, `section-hybrid` retrieves an expected document for every answerable question but still refuses 13% of them. The hybrid gate is also weak in the other direction, because the OR-joined full-text query matches almost any question. Both thresholds need tuning against a real embedding model before production use.

## Update 2026-12-13 (whole-repo review)
- `<source>`/`</source>` tags inside document text are escaped and the `doc`/`section` attribute values are HTML-escaped, so a document cannot close the fence and place text outside it. Other characters are left as is, so a model quoting the source gives readable text.
- A cited answer with empty text is treated as ungrounded.
- The old "valid citation rate" was always 100%, because verification runs before the harness sees the answer. The harness now reports **invalid citations**: the share of chunk IDs the model cited that were never retrieved, measured before they are stripped.

## Update 2026-12-14 (thresholds tuned on Azure OpenAI)
- Defaults changed from 0.35 / 0.25 to `MIN_VECTOR_SIMILARITY=0.30`, `MIN_HYBRID_VECTOR_FLOOR=0.28`, tuned on `text-embedding-3-small` retrieval scores: off-topic questions score at most 0.23, the lowest answerable question 0.38. The hybrid floor sits above 0.23 because off-topic questions can still get a stray full-text match.
- The unanswerable eval questions are on-topic and score 0.34–0.63, overlapping answerable ones, so the gate can't refuse them. The model's refusal rule and citation verification do: with `gpt-4o-mini` all 10 are refused and none of the 30 answerable ones are, on all three strategies. The gate stays as a cost filter for off-topic traffic, not the main refusal mechanism.
- `.env.example` keeps the `fake`-provider values; Ollama embeddings need their own tuning.
