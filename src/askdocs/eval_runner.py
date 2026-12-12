"""Evaluation harness: deterministic retrieval/refusal metrics + optional Ragas scoring."""

import json
import statistics
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from askdocs.config import Settings
from askdocs.models import Strategy
from askdocs.providers import Embedder, LLMProvider
from askdocs.rag import answer_question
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
    source_recall_at_k: float
    refusal_accuracy: float
    citation_validity: float
    faithfulness: float | None
    answer_relevancy: float | None
    context_recall: float | None
    median_latency_ms: float
    avg_cost_usd: float
    total_questions: int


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
    run_ragas: bool = False,
) -> StrategySummary:
    """Run all eval questions for one strategy and compute deterministic/Ragas metrics."""
    now = datetime.now(UTC)
    answerable_hits = 0
    answerable_total = 0
    refusal_correct = 0
    refusal_total = 0
    valid_citation_answers = 0
    non_refused_answers = 0
    latencies: list[float] = []
    costs: list[float] = []
    ragas_rows: list[dict[str, object]] = []

    for item in dataset:
        resp = answer_question(
            session,
            question=item.question,
            strategy=strategy,
            settings=settings,
            embedder=embedder,
            llm=llm,
            tracer=tracer,
            now=now,
            retriever=retriever,
            record_log=False,
        )
        latencies.append(resp.latency_ms)
        costs.append(resp.cost_usd)

        if item.should_refuse:
            refusal_total += 1
            if resp.refused:
                refusal_correct += 1
        else:
            answerable_total += 1
            cited_sources = {c.source_id for c in resp.citations}
            if not resp.refused and cited_sources.intersection(item.expected_sources):
                answerable_hits += 1
            if not resp.refused:
                non_refused_answers += 1
                if resp.citations:
                    valid_citation_answers += 1
            ragas_rows.append(
                {
                    "user_input": item.question,
                    "response": resp.answer,
                    "retrieved_contexts": [c.excerpt for c in resp.citations] or [""],
                    "reference": item.reference_answer,
                }
            )

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_recall: float | None = None
    if run_ragas and ragas_rows:
        faithfulness, answer_relevancy, context_recall = _run_ragas_scores(ragas_rows)

    return StrategySummary(
        strategy=strategy.value,
        provider=llm.name,
        source_recall_at_k=round(answerable_hits / max(1, answerable_total), 3),
        refusal_accuracy=round(refusal_correct / max(1, refusal_total), 3),
        citation_validity=round(valid_citation_answers / max(1, non_refused_answers), 3),
        faithfulness=faithfulness,
        answer_relevancy=answer_relevancy,
        context_recall=context_recall,
        median_latency_ms=round(statistics.median(latencies), 1) if latencies else 0.0,
        avg_cost_usd=round(sum(costs) / max(1, len(costs)), 6),
        total_questions=len(dataset),
    )


def _run_ragas_scores(rows: list[dict[str, object]]) -> tuple[float, float, float]:
    """Optional Ragas scoring (requires `uv sync --extra eval` and live LLM credentials)."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_recall, faithfulness

    ds = Dataset.from_list(rows)
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_recall])
    df = result.to_pandas()
    return (
        round(float(df["faithfulness"].mean()), 3),
        round(float(df["answer_relevancy"].mean()), 3),
        round(float(df["context_recall"].mean()), 3),
    )


def format_markdown_table(summaries: list[StrategySummary]) -> str:
    """Render evaluation summaries as a README-ready Markdown comparison table."""
    header = (
        "| Strategy | Source Recall@k | Refusal Accuracy | Faithfulness | "
        "Answer Relevancy | Context Recall | Median Latency | Avg Cost / Query |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for s in summaries:
        faith = f"{s.faithfulness:.3f}" if s.faithfulness is not None else "n/a"
        rel = f"{s.answer_relevancy:.3f}" if s.answer_relevancy is not None else "n/a"
        rec = f"{s.context_recall:.3f}" if s.context_recall is not None else "n/a"
        lines.append(
            f"| `{s.strategy}` | {s.source_recall_at_k:.1%} | {s.refusal_accuracy:.1%} | "
            f"{faith} | {rel} | {rec} | {s.median_latency_ms:.1f} ms | ${s.avg_cost_usd:.5f} |"
        )
    return "\n".join(lines)


def save_results(path: Path, summaries: list[StrategySummary], measured_at: datetime) -> None:
    payload = {
        "measured_at": measured_at.isoformat(),
        "results": [asdict(s) for s in summaries],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
