"""RAG orchestration: retrieve -> relevance gate -> prompt -> LLM -> citation check -> log."""

import time
import uuid
from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from sqlalchemy import insert
from sqlalchemy.orm import Session

from askdocs.config import Settings
from askdocs.db import QueryLog
from askdocs.models import AskResponse, Citation, QueryOutcome, Strategy
from askdocs.providers import Embedder, LLMProvider
from askdocs.retrieval import Retriever, retriever_for
from askdocs.scoring import (
    REFUSAL_MESSAGE,
    RetrievedChunk,
    estimate_cost_usd,
    mask_question_preview,
    passes_relevance_gate,
    verify_citations,
)
from askdocs.tracing import Tracer

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "qa_v1.txt"


@lru_cache(maxsize=1)
def load_system_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


def build_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    blocks = [
        f'<source id="{c.chunk_id}" doc="{c.source_id}" section="{c.section}">\n'
        f"{c.content}\n</source>"
        for c in chunks
    ]
    joined = "\n\n".join(blocks)
    return f"Sources:\n{joined}\n\nQuestion: {question.strip()}"


def answer_question(
    session: Session | None,
    *,
    question: str,
    strategy: Strategy,
    settings: Settings,
    embedder: Embedder,
    llm: LLMProvider,
    tracer: Tracer,
    now: datetime,
    retriever: Retriever | None = None,
    record_log: bool = True,
) -> AskResponse:
    """Execute one grounded RAG query and write an append-only query_log row."""
    request_id = uuid.uuid4().hex
    started = time.perf_counter()

    embed_res = embedder.embed([question])
    query_vec = embed_res.vectors[0]
    active_retriever = retriever or retriever_for(strategy, rrf_k=settings.rrf_k)
    if session is None and retriever is None:
        raise ValueError("session is required when using the default database retriever")

    chunks = active_retriever.retrieve(
        session,  # type: ignore[arg-type]
        question=question,
        query_vector=query_vec,
        chunking_mode=strategy.chunking_mode,
        top_k=settings.retrieval_top_k,
    )

    tokens_in = 0
    tokens_out = 0
    if not passes_relevance_gate(
        chunks,
        strategy,
        min_vector_similarity=settings.min_vector_similarity,
        min_hybrid_vector_floor=settings.min_hybrid_vector_floor,
    ):
        answer = REFUSAL_MESSAGE
        refused = True
        refusal_reason: str | None = "low_relevance"
        citations: list[Citation] = []
    else:
        llm_res = llm.generate(load_system_prompt(), build_user_prompt(question, chunks))
        tokens_in = llm_res.tokens_in
        tokens_out = llm_res.tokens_out
        answer, refused, refusal_reason, citations = verify_citations(llm_res.parsed, chunks)

    latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
    cost_usd = estimate_cost_usd(
        provider=llm.name,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        embed_tokens=embed_res.tokens_used,
        price_input_per_1m=settings.price_input_per_1m_usd,
        price_output_per_1m=settings.price_output_per_1m_usd,
        price_embed_per_1m=settings.price_embed_per_1m_usd,
    )
    q_preview = mask_question_preview(question)

    if record_log and session is not None:
        # inline() skips RETURNING id so the append-only read role needs only INSERT on query_log.
        session.execute(
            insert(QueryLog)
            .inline()
            .values(
                at=now,
                request_id=request_id,
                strategy=strategy,
                provider=llm.name,
                question_preview=q_preview,
                refused=refused,
                citation_count=len(citations),
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
                outcome=QueryOutcome.REFUSED if refused else QueryOutcome.OK,
            )
        )

    tracer.record_query(
        request_id=request_id,
        strategy=strategy.value,
        provider=llm.name,
        question_preview=q_preview,
        answer_preview=answer[:200],
        refused=refused,
        citation_count=len(citations),
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
    )

    return AskResponse(
        request_id=request_id,
        answer=answer,
        refused=refused,
        refusal_reason=refusal_reason,
        strategy=strategy,
        provider=llm.name,
        citations=citations,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
    )
