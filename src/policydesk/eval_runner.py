"""Evaluation harness: deterministic retrieval/refusal metrics + optional Ragas scoring."""

import asyncio
import json
import logging
import math
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from policydesk.config import Settings
from policydesk.models import Strategy
from policydesk.providers import Embedder, LLMProvider
from policydesk.rag import make_retrieve, run_rag
from policydesk.retrieval import Retriever
from policydesk.tracing import Tracer

logger = logging.getLogger("policydesk.eval")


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
    invalid_citation_rate: float
    faithfulness: float | None
    answer_relevancy: float | None
    context_recall: float | None
    ragas_rows_failed: int | None
    median_latency_ms: float
    avg_cost_usd: float
    total_questions: int


@dataclass(frozen=True)
class RagasRow:
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str


@dataclass(frozen=True)
class RagasScores:
    """Mean judge scores over the rows that scored; None when no row produced a finite score."""

    faithfulness: float | None
    answer_relevancy: float | None
    context_recall: float | None
    rows_failed: int = 0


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
    - invalid_citation_rate: chunk ids the model cited that were not among the retrieved
      chunks, over all ids it cited (measured before verify_citations strips them).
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
    cited_ids_total = 0
    cited_ids_invalid = 0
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
        retrieved_ids = {c.chunk_id for c in result.retrieved}
        cited_ids_total += len(result.raw_cited_ids)
        cited_ids_invalid += sum(1 for cid in result.raw_cited_ids if cid not in retrieved_ids)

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

    ragas = RagasScores(None, None, None)
    ragas_rows_failed: int | None = None
    if ragas_scorer is not None and ragas_rows:
        ragas = ragas_scorer(ragas_rows)
        ragas_rows_failed = ragas.rows_failed

    def _ratio(n: int, d: int) -> float:
        return round(n / max(1, d), 3)

    return StrategySummary(
        strategy=strategy.value,
        provider=llm.name,
        retrieval_recall_at_k=_ratio(retrieval_hits, answerable_total),
        citation_recall=_ratio(citation_hits, answerable_total),
        false_refusal_rate=_ratio(false_refusals, answerable_total),
        refusal_accuracy=_ratio(refusal_correct, refusal_total),
        invalid_citation_rate=_ratio(cited_ids_invalid, cited_ids_total),
        faithfulness=ragas.faithfulness,
        answer_relevancy=ragas.answer_relevancy,
        context_recall=ragas.context_recall,
        ragas_rows_failed=ragas_rows_failed,
        median_latency_ms=round(statistics.median(latencies), 1) if latencies else 0.0,
        avg_cost_usd=round(sum(costs) / max(1, len(costs)), 6),
        total_questions=len(dataset),
    )


def _finite_mean(values: list[float]) -> float | None:
    """Mean of finite values (Ragas returns NaN when it finds nothing to judge)."""
    finite = [v for v in values if math.isfinite(v)]
    return round(sum(finite) / len(finite), 3) if finite else None


async def _score_rows(
    rows: list[RagasRow], faith: Any, relevancy: Any, recall: Any, concurrency: int
) -> RagasScores:
    """Score every row in one event loop; a failing row is counted and skipped, not fatal."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(row: RagasRow) -> tuple[float, float, float] | None:
        async with semaphore:
            try:
                f = await faith.ascore(
                    user_input=row.user_input,
                    response=row.response,
                    retrieved_contexts=row.retrieved_contexts,
                )
                r = await relevancy.ascore(user_input=row.user_input, response=row.response)
                c = await recall.ascore(
                    user_input=row.user_input,
                    retrieved_contexts=row.retrieved_contexts,
                    reference=row.reference,
                )
            except Exception as exc:
                logger.warning("ragas row failed", extra={"fields": {"error": type(exc).__name__}})
                return None
            return float(f.value), float(r.value), float(c.value)

    results = await asyncio.gather(*(one(row) for row in rows))
    scored = [r for r in results if r is not None]
    return RagasScores(
        faithfulness=_finite_mean([r[0] for r in scored]),
        answer_relevancy=_finite_mean([r[1] for r in scored]),
        context_recall=_finite_mean([r[2] for r in scored]),
        rows_failed=len(results) - len(scored),
    )


def make_ragas_scorer(settings: Settings, *, concurrency: int = 4) -> RagasScorer:
    """Build a Ragas LLM-judge scorer on the configured provider (Azure OpenAI or Ollama).

    Requires ``uv sync --extra eval``. The fake provider has no real model to judge with.
    Ragas 0.4 collections metrics are async, so the clients are the async OpenAI clients
    and all rows are scored inside a single event loop.
    """
    if settings.provider == "fake":
        raise SystemExit("--ragas needs PROVIDER=azure or ollama (fake has no judge model)")
    try:
        from openai import AsyncAzureOpenAI, AsyncOpenAI
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise SystemExit("--ragas needs the eval extra: uv sync --extra eval") from exc

    def _build() -> tuple[Any, Any, Any]:
        client: Any
        if settings.provider == "azure":
            key = settings.azure_openai_api_key
            client = AsyncAzureOpenAI(
                azure_endpoint=settings.azure_openai_endpoint,
                api_key=key.get_secret_value() if key else "",
                api_version=settings.azure_openai_api_version,
            )
            chat_model = settings.azure_openai_chat_deployment
            embed_model = settings.azure_openai_embed_deployment
        else:
            # Ollama serves an OpenAI-compatible API under /v1; the key is required but unused.
            client = AsyncOpenAI(
                base_url=f"{settings.ollama_base_url.rstrip('/')}/v1", api_key="ollama"
            )
            chat_model = settings.ollama_chat_model
            embed_model = settings.ollama_embed_model
        judge: Any = llm_factory(chat_model, provider="openai", client=client)
        embeddings: Any = embedding_factory(provider="openai", model=embed_model, client=client)
        return (
            Faithfulness(llm=judge),
            AnswerRelevancy(llm=judge, embeddings=embeddings),
            ContextRecall(llm=judge),
        )

    def _score(rows: list[RagasRow]) -> RagasScores:
        async def run() -> RagasScores:
            # Clients are created inside the loop that uses them, so their HTTP pools
            # never outlive it.
            faith, relevancy, recall = _build()
            return await _score_rows(rows, faith, relevancy, recall, concurrency)

        return asyncio.run(run())

    return _score


def format_markdown_table(summaries: list[StrategySummary]) -> str:
    """Render evaluation summaries as a README-ready Markdown comparison table."""
    header = (
        "| Strategy | Retrieval Recall@k | Citation Recall | False Refusals | "
        "Refusal Accuracy | Invalid Citations | Faithfulness | Answer Relevancy | "
        "Context Recall | Median Latency | Avg Cost / Query |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for s in summaries:
        faith = f"{s.faithfulness:.3f}" if s.faithfulness is not None else "n/a"
        rel = f"{s.answer_relevancy:.3f}" if s.answer_relevancy is not None else "n/a"
        rec = f"{s.context_recall:.3f}" if s.context_recall is not None else "n/a"
        if s.ragas_rows_failed:
            rec += f" ({s.ragas_rows_failed} rows failed)"
        lines.append(
            f"| `{s.strategy}` | {s.retrieval_recall_at_k:.1%} | {s.citation_recall:.1%} | "
            f"{s.false_refusal_rate:.1%} | {s.refusal_accuracy:.1%} | "
            f"{s.invalid_citation_rate:.1%} | {faith} | {rel} | {rec} | "
            f"{s.median_latency_ms:.1f} ms | ${s.avg_cost_usd:.5f} |"
        )
    return "\n".join(lines)


def save_results(path: Path, summaries: list[StrategySummary], measured_at: datetime) -> None:
    payload = {
        "measured_at": measured_at.isoformat(),
        "results": [asdict(s) for s in summaries],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
