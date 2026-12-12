"""Unit tests for RAG orchestration and document/PDF ingestion helpers."""

from __future__ import annotations

import io
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from pypdf import PdfWriter

from askdocs.config import Settings
from askdocs.errors import ValidationError
from askdocs.ingest import extract_pdf_text, extract_title, sha256_text
from askdocs.models import RawLLMAnswer, Strategy
from askdocs.providers import FakeEmbedder, FakeLLMProvider, LLMResult
from askdocs.rag import answer_question, build_user_prompt
from askdocs.scoring import REFUSAL_MESSAGE, RetrievedChunk
from askdocs.tracing import Tracer
from tests.conftest import InMemoryCorpusRetriever


def test_ingest_helpers_title_hash_and_pdf() -> None:
    assert extract_title("# Swanvik Pet Policy\nBody", "fallback") == "Swanvik Pet Policy"
    assert extract_title("No heading here", "my-doc") == "my-doc"
    assert len(sha256_text("hello")) == 64

    # Corrupt PDF bytes -> ValidationError
    with pytest.raises(ValidationError, match="not a valid PDF"):
        extract_pdf_text(b"not a pdf")

    # Blank/image-only PDF -> ValidationError
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    with pytest.raises(ValidationError, match="no extractable text"):
        extract_pdf_text(buf.getvalue())

    # Mocked PdfReader with text -> extracts page text
    fake_page = MagicMock()
    fake_page.extract_text.return_value = "Lease terms: 12 months."
    fake_reader = MagicMock()
    fake_reader.pages = [fake_page]
    with patch("askdocs.ingest.PdfReader", return_value=fake_reader):
        assert extract_pdf_text(b"%PDF-1.4") == "## Page 1\n\nLease terms: 12 months."


def test_build_user_prompt_includes_xml_delimiters() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id=42,
            source_id="03-pet-policy",
            title="Pet Policy",
            section="Fees",
            content="Monthly pet rent is $45.",
            vector_score=0.8,
        )
    ]
    prompt = build_user_prompt("What is pet rent?", chunks)
    assert '<source id="42" doc="03-pet-policy" section="Fees">' in prompt
    assert "Monthly pet rent is $45." in prompt


def test_answer_question_happy_path_and_refusal(settings: Settings, now_utc: datetime) -> None:
    embedder = FakeEmbedder(settings.embedding_dimensions)
    llm = FakeLLMProvider()
    tracer = Tracer(settings)
    retriever = InMemoryCorpusRetriever(embedder, strategy=Strategy.SECTION_HYBRID)

    ans = answer_question(
        None,
        question="What are the quiet hours at Swanvik properties?",
        strategy=Strategy.SECTION_HYBRID,
        settings=settings,
        embedder=embedder,
        llm=llm,
        tracer=tracer,
        now=now_utc,
        retriever=retriever,
        record_log=False,
    )
    assert ans.refused is False
    assert len(ans.citations) >= 1
    assert ans.strategy == Strategy.SECTION_HYBRID

    refused = answer_question(
        None,
        question="What is the quantum cryptography protocol for Mars rovers?",
        strategy=Strategy.SECTION_HYBRID,
        settings=settings,
        embedder=embedder,
        llm=llm,
        tracer=tracer,
        now=now_utc,
        retriever=retriever,
        record_log=False,
    )
    assert refused.refused is True
    assert refused.answer == REFUSAL_MESSAGE
    assert refused.citations == []
    assert refused.cost_usd == 0.0


def test_answer_question_converts_hallucinated_citations_to_refusal(
    settings: Settings, now_utc: datetime
) -> None:
    embedder = FakeEmbedder(settings.embedding_dimensions)
    tracer = Tracer(settings)
    retriever = InMemoryCorpusRetriever(embedder, strategy=Strategy.SECTION_HYBRID)

    class HallucinatingLLM:
        name = "fake"

        def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
            del system_prompt, user_prompt
            return LLMResult(
                parsed=RawLLMAnswer(
                    answer="Rent is free forever.", cited_chunk_ids=[999999], refused=False
                ),
                tokens_in=10,
                tokens_out=5,
            )

    res = answer_question(
        None,
        question="What are the quiet hours at Swanvik properties?",
        strategy=Strategy.SECTION_HYBRID,
        settings=settings,
        embedder=embedder,
        llm=HallucinatingLLM(),
        tracer=tracer,
        now=now_utc,
        retriever=retriever,
        record_log=False,
    )
    assert res.refused is True
    assert res.refusal_reason == "ungrounded_answer"
    assert res.citations == []
