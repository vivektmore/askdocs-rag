"""Unit tests for eval metric definitions and the Ragas judge wiring."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from policydesk.eval_runner import (
    EvalItem,
    RagasRow,
    RagasScores,
    _score_rows,
    evaluate_strategy,
    make_ragas_scorer,
)
from policydesk.models import ChunkingMode, RawLLMAnswer, Strategy
from policydesk.providers import EmbedResult, LLMResult
from policydesk.scoring import RetrievedChunk
from policydesk.tracing import Tracer
from tests.conftest import make_test_settings

_FULL_TEXT = "Quiet hours run from 10 PM to 7 AM every day. " * 20


class _StubEmbedder:
    name = "fake"
    dimensions = 64

    def embed(self, texts: list[str]) -> EmbedResult:
        return EmbedResult(vectors=[[1.0] + [0.0] * 63 for _ in texts], tokens_used=0)


class _ScriptedLLM:
    """Answers questions starting with 'answer' (citing chunk 1); refuses everything else."""

    name = "fake"

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        question = user_prompt.lower().split("question:", 1)[-1]
        if "answer" in question:
            parsed = RawLLMAnswer(answer="Quiet hours are 10 PM to 7 AM.", cited_chunk_ids=[1])
        else:
            parsed = RawLLMAnswer(answer="", refused=True)
        return LLMResult(parsed=parsed, tokens_in=0, tokens_out=0)


class _StaticRetriever:
    def retrieve(
        self,
        session: object,
        *,
        question: str,
        query_vector: list[float],
        chunking_mode: ChunkingMode,
        top_k: int,
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=1,
                source_id="house-rules",
                title="House Rules",
                section="Quiet Hours",
                content=_FULL_TEXT,
                vector_score=0.9,
                combined_score=0.9,
            )
        ]


def test_metrics_separate_retrieval_from_citation_and_ragas_skips_refusals() -> None:
    settings = make_test_settings(embedding_dimensions=64)
    dataset = [
        EvalItem("a1", "answer: quiet hours?", ("house-rules",), "10 PM to 7 AM", False),
        EvalItem("a2", "refuse me: quiet hours?", ("house-rules",), "10 PM to 7 AM", False),
        EvalItem("u1", "mortgage pre-approval?", (), "", True),
    ]
    seen: list[RagasRow] = []

    def scorer(rows: list[RagasRow]) -> RagasScores:
        seen.extend(rows)
        return RagasScores(0.9, 0.8, 0.7)

    summary = evaluate_strategy(
        None,
        dataset,
        strategy=Strategy.SECTION_HYBRID,
        settings=settings,
        embedder=_StubEmbedder(),
        llm=_ScriptedLLM(),
        tracer=Tracer(settings),
        retriever=_StaticRetriever(),
        ragas_scorer=scorer,
    )

    assert summary.retrieval_recall_at_k == 1.0  # both answerable questions retrieved the source
    assert summary.citation_recall == 0.5  # only one was answered with a citation
    assert summary.false_refusal_rate == 0.5
    assert summary.refusal_accuracy == 1.0
    ragas = (summary.faithfulness, summary.answer_relevancy, summary.context_recall)
    assert ragas == (0.9, 0.8, 0.7)
    assert [r.user_input for r in seen] == ["answer: quiet hours?"]
    assert seen[0].retrieved_contexts == [_FULL_TEXT]  # full chunk text, not a 240-char excerpt


def test_ragas_scorer_refuses_fake_provider() -> None:
    with pytest.raises(SystemExit, match="PROVIDER=azure or ollama"):
        make_ragas_scorer(make_test_settings())


def test_ragas_scores_skip_nan_and_failed_rows() -> None:
    def metric(*values: object) -> MagicMock:
        m = MagicMock()
        results = [v if isinstance(v, Exception) else MagicMock(value=v) for v in values]
        m.ascore = AsyncMock(side_effect=results)
        return m

    rows = [RagasRow(f"q{i}", "a", ["ctx"], "ref") for i in range(3)]
    faith = metric(1.0, float("nan"), RuntimeError("judge returned bad JSON"))
    rel = metric(0.5, 0.7)
    recall = metric(float("nan"), 0.2)
    scores = asyncio.run(_score_rows(rows, faith, rel, recall, concurrency=1))
    assert scores == RagasScores(
        faithfulness=1.0, answer_relevancy=0.6, context_recall=0.2, rows_failed=1
    )


def test_ragas_scorer_wires_async_clients_end_to_end() -> None:
    """Build the real Ragas objects and push one embedding call through a stub transport."""
    pytest.importorskip("ragas")
    import httpx
    import openai

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/embeddings")
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "nomic-embed-text",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    class StubbedAsyncOpenAI(openai.AsyncOpenAI):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(
                **kwargs,  # type: ignore[arg-type]
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            )

    captured: dict[str, object] = {}

    async def fake_score_rows(
        rows: list[RagasRow], faith: object, relevancy: object, recall: object, concurrency: int
    ) -> RagasScores:
        captured["vector"] = await relevancy.embeddings.aembed_text("hello")  # type: ignore[attr-defined]
        return RagasScores(None, None, None)

    settings = make_test_settings(provider="ollama", embedding_dimensions=768)
    with (
        patch("openai.AsyncOpenAI", StubbedAsyncOpenAI),
        patch("policydesk.eval_runner._score_rows", fake_score_rows),
    ):
        scorer = make_ragas_scorer(settings)
        scorer([RagasRow("q", "a", ["ctx"], "ref")])
    assert captured["vector"] == [0.1, 0.2]


def test_ragas_scorer_uses_configured_azure_deployment() -> None:
    pytest.importorskip("ragas")
    settings = make_test_settings(
        provider="azure",
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key=SecretStr("test-key-not-real"),
    )
    captured: dict[str, object] = {}

    async def fake_score_rows(
        rows: list[RagasRow], faith: object, relevancy: object, recall: object, concurrency: int
    ) -> RagasScores:
        captured["relevancy"] = relevancy
        return RagasScores(None, None, None)

    with (
        patch("ragas.llms.llm_factory", wraps=__import__("ragas.llms").llms.llm_factory) as llm_f,
        patch("policydesk.eval_runner._score_rows", fake_score_rows),
    ):
        make_ragas_scorer(settings)([RagasRow("q", "a", ["ctx"], "ref")])
    assert llm_f.call_args.args[0] == settings.azure_openai_chat_deployment
    assert type(llm_f.call_args.kwargs["client"]).__name__ == "AsyncAzureOpenAI"
    embeddings = captured["relevancy"].embeddings  # type: ignore[attr-defined]
    assert embeddings.is_async is True
    assert embeddings.model == settings.azure_openai_embed_deployment


class _HallucinatingLLM:
    """Cites the retrieved chunk plus two ids that were never retrieved."""

    name = "fake"

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        parsed = RawLLMAnswer(answer="Quiet hours are 10 PM to 7 AM.", cited_chunk_ids=[1, 98, 99])
        return LLMResult(parsed=parsed, tokens_in=0, tokens_out=0)


def test_invalid_citation_rate_counts_ids_stripped_by_verification() -> None:
    settings = make_test_settings(embedding_dimensions=64)
    dataset = [EvalItem("a1", "answer: quiet hours?", ("house-rules",), "10 PM to 7 AM", False)]

    summary = evaluate_strategy(
        None,
        dataset,
        strategy=Strategy.SECTION_HYBRID,
        settings=settings,
        embedder=_StubEmbedder(),
        llm=_HallucinatingLLM(),
        tracer=Tracer(settings),
        retriever=_StaticRetriever(),
    )

    # The answer still passes (chunk 1 is valid), but 2 of the 3 cited ids were invented.
    assert summary.citation_recall == 1.0
    assert summary.invalid_citation_rate == 0.667


def test_invalid_citation_rate_is_zero_when_model_cites_only_retrieved_chunks() -> None:
    settings = make_test_settings(embedding_dimensions=64)
    dataset = [EvalItem("a1", "answer: quiet hours?", ("house-rules",), "10 PM to 7 AM", False)]

    summary = evaluate_strategy(
        None,
        dataset,
        strategy=Strategy.SECTION_HYBRID,
        settings=settings,
        embedder=_StubEmbedder(),
        llm=_ScriptedLLM(),
        tracer=Tracer(settings),
        retriever=_StaticRetriever(),
    )

    assert summary.invalid_citation_rate == 0.0
