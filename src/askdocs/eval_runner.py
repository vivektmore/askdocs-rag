"""Evaluation harness: deterministic retrieval/refusal metrics + optional Ragas scoring."""

import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from askdocs.config import Settings
from askdocs.models import Strategy
from askdocs.providers import Embedder, LLMProvider
from askdocs.rag import make_retrieve, run_rag
from askdocs.retrieval import Retriever
from askdocs.tracing import Tracer


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    expected_sources: tuple[str, ...]
    reference_answer: str
    should_refuse: bool


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    provider: str
    retrieval_recall_at_k: float
    citation_recall: float
    false_refusal_rate: float
    refusal_accuracy: float
    citation_validity: float
    faithfulness: float | None
    answer_relevancy: float | None
    context_recall: float | None
    median_latency_ms: float
    avg_cost_usd: float
    total_questions: int


@dataclass(frozen=True)
class RagasRow:
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str


RagasScores = tuple[float, float, float]
RagasScorer = Callable[[list[RagasRow]], RagasScores]


def load_eval_dataset(path: Path) -> list[EvalItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalItem(
            id=str(item["id"]),
            question=str(item["question"]),
            expected_sources=tuple(str(s) for s in item.get("expected_sources", [])),
            reference_answer=str(item.get("reference_answer", "")),
            should_refuse=bool(item.get("should_refuse", False)),
        )
        for item in raw
    ]


def evaluate_strategy(
    session: Session | None,
    dataset: list[EvalItem],
    *,
    strategy: Strategy,
    settings: Settings,
    embedder: Embedder,
    llm: LLMProvider,
    tracer: Tracer,
    retriever: Retriever | None = None,
    ragas_scorer: RagasScorer | None = None,
) -> StrategySummary:
    """Run all eval questions for one strategy and score deterministic and optional Ragas metrics.

    - retrieval_recall_at_k: answerable questions where an expected source is in the top-k chunks.
    - citation_recall: answerable questions answered with a citation to an expected source.
    - false_refusal_rate: answerable questions the pipeline refused.
    - Ragas judges only answered (non-refused) answerable questions, using the full retrieved
      chunk texts as contexts.
    """
    retrieve = make_retrieve(session, strategy, settings, retriever)
    retrieval_hits = 0
    citation_hits = 0
    false_refusals = 0
    answerable_total = 0
    refusal_correct = 0
    refusal_total = 0
    valid_citation_answers = 0
    non_refused_answers = 0
    latencies: list[float] = []
    costs: list[float] = []
    ragas_rows: list[RagasRow] = []

    for item in dataset:
        result = run_rag(
            question=item.question,
            strategy=strategy,
            settings=settings,
            embedder=embedder,
            llm=llm,
            tracer=tracer,
            retrieve=retrieve,
        )
        resp = result.response
        latencies.append(resp.latency_ms)
        costs.append(resp.cost_usd)

        if item.should_refuse:
            refusal_total += 1
            if resp.refused:
                refusal_correct += 1
            continue

        answerable_total += 1
        expected = set(item.expected_sources)
        if expected.intersection(c.source_id for c in result.retrieved):
            retrieval_hits += 1
        if resp.refused:
            false_refusals += 1
            continue
        non_refused_answers += 1
        if resp.citations:
            valid_citation_answers += 1
        if expected.intersection(c.source_id for c in resp.citations):
            citation_hits += 1
        ragas_rows.append(
            RagasRow(
                user_input=item.question,
                response=resp.answer,
                retrieved_contexts=[c.content for c in result.retrieved],
                reference=item.reference_answer,
            )
        )

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_recall: float | None = None
    if ragas_scorer is not None and ragas_rows:
        faithfulness, answer_relevancy, context_recall = ragas_scorer(ragas_rows)

    def _ratio(n: int, d: int) -> float:
        return round(n / max(1, d), 3)

    return StrategySummary(
        strategy=strategy.value,
        provider=llm.name,
        retrieval_recall_at_k=_ratio(retrieval_hits, answerable_total),
        citation_recall=_ratio(citation_hits, answerable_total),
        false_refusal_rate=_ratio(false_refusals, answerable_total),
        refusal_accuracy=_ratio(refusal_correct, refusal_total),
        citation_validity=_ratio(valid_citation_answers, non_refused_answers),
        faithfulness=faithfulness,
        answer_relevancy=answer_relevancy,
        context_recall=context_recall,
        median_latency_ms=round(statistics.median(latencies), 1) if latencies else 0.0,
        avg_cost_usd=round(sum(costs) / max(1, len(costs)), 6),
        total_questions=len(dataset),
    )


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 3)


def make_ragas_scorer(settings: Settings) -> RagasScorer:
    """Build a Ragas LLM-judge scorer on the configured provider (Azure OpenAI or Ollama).

    Requires ``uv sync --extra eval``. The fake provider has no real model to judge with.
    """
    if settings.provider == "fake":
        raise SystemExit("--ragas needs PROVIDER=azure or ollama (fake has no judge model)")
    try:
        from openai import AzureOpenAI, OpenAI
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise SystemExit("--ragas needs the eval extra: uv sync --extra eval") from exc

    client: Any
    if settings.provider == "azure":
        key = settings.azure_openai_api_key
        client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=key.get_secret_value() if key else "",
            api_version=settings.azure_openai_api_version,
        )
        chat_model = settings.azure_openai_chat_deployment
        embed_model = settings.azure_openai_embed_deployment
    else:
        # Ollama serves an OpenAI-compatible API under /v1; the key is required but unused.
        client = OpenAI(base_url=f"{settings.ollama_base_url.rstrip('/')}/v1", api_key="ollama")
        chat_model = settings.ollama_chat_model
        embed_model = settings.ollama_embed_model

    judge: Any = llm_factory(chat_model, provider="openai", client=client)
    embeddings: Any = embedding_factory(provider="openai", model=embed_model, client=client)
    faith: Any = Faithfulness(llm=judge)
    relevancy: Any = AnswerRelevancy(llm=judge, embeddings=embeddings)
    recall: Any = ContextRecall(llm=judge)

    def _score(rows: list[RagasRow]) -> RagasScores:
        f_vals: list[float] = []
        r_vals: list[float] = []
        c_vals: list[float] = []
        for row in rows:
            f_vals.append(
                float(
                    faith.score(
                        user_input=row.user_input,
                        response=row.response,
                        retrieved_contexts=row.retrieved_contexts,
                    ).value
                )
            )
            r_vals.append(
                float(relevancy.score(user_input=row.user_input, response=row.response).value)
            )
            c_vals.append(
                float(
                    recall.score(
                        user_input=row.user_input,
                        retrieved_contexts=row.retrieved_contexts,
                        reference=row.reference,
                    ).value
                )
            )
        return _mean(f_vals), _mean(r_vals), _mean(c_vals)

    return _score


def format_markdown_table(summaries: list[StrategySummary]) -> str:
    """Render evaluation summaries as a README-ready Markdown comparison table."""
    header = (
        "| Strategy | Retrieval Recall@k | Citation Recall | False Refusals | "
        "Refusal Accuracy | Faithfulness | Answer Relevancy | Context Recall | "
        "Median Latency | Avg Cost / Query |\n"
        "|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for s in summaries:
        faith = f"{s.faithfulness:.3f}" if s.faithfulness is not None else "n/a"
        rel = f"{s.answer_relevancy:.3f}" if s.answer_relevancy is not None else "n/a"
        rec = f"{s.context_recall:.3f}" if s.context_recall is not None else "n/a"
        lines.append(
            f"| `{s.strategy}` | {s.retrieval_recall_at_k:.1%} | {s.citation_recall:.1%} | "
            f"{s.false_refusal_rate:.1%} | {s.refusal_accuracy:.1%} | {faith} | {rel} | {rec} | "
            f"{s.median_latency_ms:.1f} ms | ${s.avg_cost_usd:.5f} |"
        )
    return "\n".join(lines)


def save_results(path: Path, summaries: list[StrategySummary], measured_at: datetime) -> None:
    payload = {
        "measured_at": measured_at.isoformat(),
        "results": [asdict(s) for s in summaries],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
