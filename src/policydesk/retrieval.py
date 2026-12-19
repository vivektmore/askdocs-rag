"""Retrieval Protocol and Postgres implementations (vector cosine + hybrid RRF)."""

import re
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from policydesk.db import Chunk, Document
from policydesk.models import ChunkingMode, Strategy
from policydesk.scoring import RetrievedChunk, rrf_merge

_FTS_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FTS_OPERATORS = frozenset({"and", "or", "not"})


def _fts_query_text(question: str) -> str | None:
    """Build an OR-joined websearch query so natural-language fillers don't zero FTS hits."""
    tokens = [
        t for t in _FTS_TOKEN_RE.findall(question.lower()) if len(t) > 1 and t not in _FTS_OPERATORS
    ]
    if not tokens:
        return None
    return " OR ".join(tokens)


class Retriever(Protocol):
    def retrieve(
        self,
        session: Session,
        *,
        question: str,
        query_vector: list[float],
        chunking_mode: ChunkingMode,
        top_k: int,
    ) -> list[RetrievedChunk]: ...


def _vector_search(
    session: Session,
    *,
    query_vector: list[float],
    chunking_mode: ChunkingMode,
    limit: int,
) -> list[RetrievedChunk]:
    # The id tiebreak keeps the order deterministic and makes this an exact (sequential) scan;
    # at this corpus size that's fine. Dropping it would let pgvector use the HNSW index, which then
    # needs hnsw.iterative_scan so the chunking_mode filter can't return fewer than ``limit``.
    distance = Chunk.embedding.cosine_distance(query_vector)
    similarity = (1.0 - distance).label("vector_score")
    stmt = (
        select(Chunk, Document, similarity)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.chunking_mode == chunking_mode)
        .order_by(distance.asc(), Chunk.id.asc())
        .limit(limit)
    )
    rows = session.execute(stmt).all()
    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            source_id=doc.source_id,
            title=doc.title,
            section=chunk.section,
            content=chunk.content,
            vector_score=max(0.0, float(score)),
            combined_score=max(0.0, float(score)),
        )
        for chunk, doc, score in rows
    ]


def _fts_search(
    session: Session,
    *,
    question: str,
    query_vector: list[float],
    chunking_mode: ChunkingMode,
    limit: int,
) -> list[RetrievedChunk]:
    query_text = _fts_query_text(question)
    if query_text is None:
        return []
    ts_query = func.websearch_to_tsquery("english", query_text)
    fts_rank = func.ts_rank_cd(Chunk.tsv, ts_query).label("fts_score")
    vec_sim = (1.0 - Chunk.embedding.cosine_distance(query_vector)).label("vector_score")
    stmt = (
        select(Chunk, Document, vec_sim, fts_rank)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.chunking_mode == chunking_mode, Chunk.tsv.op("@@")(ts_query))
        .order_by(fts_rank.desc(), Chunk.id.asc())
        .limit(limit)
    )
    rows = session.execute(stmt).all()
    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            source_id=doc.source_id,
            title=doc.title,
            section=chunk.section,
            content=chunk.content,
            vector_score=max(0.0, float(v_score)),
            fts_score=max(0.0, float(f_score)),
        )
        for chunk, doc, v_score, f_score in rows
    ]


class VectorRetriever:
    """Dense pgvector cosine similarity retriever."""

    def retrieve(
        self,
        session: Session,
        *,
        question: str,
        query_vector: list[float],
        chunking_mode: ChunkingMode,
        top_k: int,
    ) -> list[RetrievedChunk]:
        del question
        return _vector_search(
            session, query_vector=query_vector, chunking_mode=chunking_mode, limit=top_k
        )


class HybridRRFRetriever:
    """Hybrid pgvector cosine + Postgres full-text tsvector merged with RRF."""

    def __init__(self, rrf_k: int = 60) -> None:
        self._rrf_k = rrf_k

    def retrieve(
        self,
        session: Session,
        *,
        question: str,
        query_vector: list[float],
        chunking_mode: ChunkingMode,
        top_k: int,
    ) -> list[RetrievedChunk]:
        candidate_k = max(top_k * 3, 15)
        vec_hits = _vector_search(
            session, query_vector=query_vector, chunking_mode=chunking_mode, limit=candidate_k
        )
        fts_hits = _fts_search(
            session,
            question=question,
            query_vector=query_vector,
            chunking_mode=chunking_mode,
            limit=candidate_k,
        )
        return rrf_merge(vec_hits, fts_hits, k=self._rrf_k, top_k=top_k)


def retriever_for(strategy: Strategy, *, rrf_k: int = 60) -> Retriever:
    if strategy is Strategy.SECTION_HYBRID:
        return HybridRRFRetriever(rrf_k=rrf_k)
    return VectorRetriever()
