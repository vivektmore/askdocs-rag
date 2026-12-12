"""Deterministic 40-question evaluation test across all 3 retrieval strategies."""

from __future__ import annotations

from askdocs.eval_runner import evaluate_strategy, load_eval_dataset
from askdocs.models import Strategy
from askdocs.providers import FakeEmbedder, FakeLLMProvider
from askdocs.tracing import Tracer
from tests.conftest import EVAL_DATASET_PATH, InMemoryCorpusRetriever


def test_deterministic_40_question_eval_all_strategies() -> None:
    from tests.conftest import make_test_settings

    settings = make_test_settings(
        embedding_dimensions=1536, min_vector_similarity=0.20, min_hybrid_vector_floor=0.14
    )
    dataset = load_eval_dataset(EVAL_DATASET_PATH)
    embedder = FakeEmbedder(settings.embedding_dimensions)
    llm = FakeLLMProvider()
    tracer = Tracer(settings)

    results = {}
    for strategy in (Strategy.FIXED_VECTOR, Strategy.SECTION_VECTOR, Strategy.SECTION_HYBRID):
        retriever = InMemoryCorpusRetriever(embedder, strategy=strategy)
        summary = evaluate_strategy(
            None,
            dataset,
            strategy=strategy,
            settings=settings,
            embedder=embedder,
            llm=llm,
            tracer=tracer,
            retriever=retriever,
            run_ragas=False,
        )
        results[strategy] = summary
        assert summary.total_questions == 40
        assert summary.citation_validity == 1.0
        assert summary.avg_cost_usd == 0.0

    hybrid = results[Strategy.SECTION_HYBRID]
    assert hybrid.source_recall_at_k > results[Strategy.FIXED_VECTOR].source_recall_at_k
    assert hybrid.source_recall_at_k >= 0.65
    assert hybrid.refusal_accuracy >= 0.80
