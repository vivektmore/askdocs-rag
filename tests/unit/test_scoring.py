"""Unit tests for RRF merging, relevance gating, citation verification, and cost math."""

from __future__ import annotations

import pytest

from policydesk.models import RawLLMAnswer, Strategy
from policydesk.scoring import (
    REFUSAL_MESSAGE,
    RetrievedChunk,
    estimate_cost_usd,
    mask_question_preview,
    passes_relevance_gate,
    rrf_merge,
    verify_citations,
)


def _chunk(
    cid: int, *, vec: float = 0.5, fts: float = 0.0, content: str = "Policy text"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        source_id=f"doc-{cid}",
        title=f"Doc {cid}",
        section="Section A",
        content=content,
        vector_score=vec,
        fts_score=fts,
        combined_score=vec,
    )


def test_rrf_merge_boosts_chunks_in_both_lists() -> None:
    v1 = _chunk(1, vec=0.80)
    v2 = _chunk(2, vec=0.70)
    f1 = _chunk(2, vec=0.70, fts=0.90)
    f2 = _chunk(3, vec=0.40, fts=0.60)
    merged = rrf_merge([v1, v2], [f1, f2], k=60, top_k=3)
    assert [c.chunk_id for c in merged] == [2, 1, 3]
    assert merged[0].fts_score == pytest.approx(0.90)
    assert merged[0].combined_score > merged[1].combined_score


def test_passes_relevance_gate_vector_and_hybrid() -> None:
    assert not passes_relevance_gate(
        [], Strategy.SECTION_HYBRID, min_vector_similarity=0.35, min_hybrid_vector_floor=0.25
    )
    low = [_chunk(1, vec=0.20, fts=0.8)]
    assert not passes_relevance_gate(
        low, Strategy.FIXED_VECTOR, min_vector_similarity=0.35, min_hybrid_vector_floor=0.25
    )
    assert not passes_relevance_gate(
        low, Strategy.SECTION_HYBRID, min_vector_similarity=0.35, min_hybrid_vector_floor=0.25
    )

    hybrid_ok = [_chunk(1, vec=0.28, fts=0.5)]
    assert not passes_relevance_gate(
        hybrid_ok, Strategy.SECTION_VECTOR, min_vector_similarity=0.35, min_hybrid_vector_floor=0.25
    )
    assert passes_relevance_gate(
        hybrid_ok, Strategy.SECTION_HYBRID, min_vector_similarity=0.35, min_hybrid_vector_floor=0.25
    )

    vec_ok = [_chunk(1, vec=0.40, fts=0.0)]
    assert passes_relevance_gate(
        vec_ok, Strategy.SECTION_VECTOR, min_vector_similarity=0.35, min_hybrid_vector_floor=0.25
    )


def test_verify_citations_valid_deduped_and_stripped() -> None:
    retrieved = [_chunk(10, content="A" * 300), _chunk(11, content="Short excerpt")]
    raw = RawLLMAnswer(answer="Late fee is $50.", cited_chunk_ids=[10, 999, 10, 11], refused=False)
    answer, refused, reason, citations = verify_citations(raw, retrieved, max_excerpt_chars=50)
    assert answer == "Late fee is $50."
    assert not refused
    assert reason is None
    assert [c.chunk_id for c in citations] == [10, 11]
    assert citations[0].excerpt.endswith("...")
    assert len(citations[0].excerpt) <= 50


def test_verify_citations_converts_ungrounded_to_refusal() -> None:
    retrieved = [_chunk(10)]
    raw = RawLLMAnswer(answer="Invented claim", cited_chunk_ids=[999], refused=False)
    answer, refused, reason, citations = verify_citations(raw, retrieved)
    assert refused is True
    assert reason == "ungrounded_answer"
    assert answer == REFUSAL_MESSAGE
    assert citations == []


def test_verify_citations_preserves_explicit_model_refusal() -> None:
    retrieved = [_chunk(10)]
    raw = RawLLMAnswer(answer="Not covered.", cited_chunk_ids=[], refused=True)
    answer, refused, reason, citations = verify_citations(raw, retrieved)
    assert refused is True
    assert reason == "model_refused"
    assert answer == REFUSAL_MESSAGE
    assert citations == []


def test_estimate_cost_and_mask_preview() -> None:
    assert (
        estimate_cost_usd(
            provider="fake",
            tokens_in=1000,
            tokens_out=500,
            embed_tokens=200,
            price_input_per_1m=0.15,
            price_output_per_1m=0.60,
            price_embed_per_1m=0.02,
        )
        == 0.0
    )
    cost = estimate_cost_usd(
        provider="azure",
        tokens_in=1_000_000,
        tokens_out=1_000_000,
        embed_tokens=1_000_000,
        price_input_per_1m=0.15,
        price_output_per_1m=0.60,
        price_embed_per_1m=0.02,
    )
    assert cost == pytest.approx(0.77)

    masked = mask_question_preview(
        "Email tenant@example.com or call 555-0142 for help", max_chars=60
    )
    assert "tenant@example.com" not in masked
    assert "555-0142" not in masked
    assert "[redacted-email]" in masked
    assert "[redacted-phone]" in masked


def test_cited_but_empty_answer_is_treated_as_ungrounded() -> None:
    chunk = RetrievedChunk(
        chunk_id=3,
        source_id="03-pet-policy",
        title="Pet Policy",
        section="Fees",
        content="Monthly pet rent is $45.",
        vector_score=0.8,
    )
    raw = RawLLMAnswer(answer="   ", cited_chunk_ids=[3], refused=False)
    answer, refused, reason, citations = verify_citations(raw, [chunk])
    assert refused is True
    assert reason == "ungrounded_answer"
    assert citations == []
    assert answer == REFUSAL_MESSAGE
