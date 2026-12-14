"""Structured JSON logging and optional Langfuse tracing wrapper."""

import logging
from typing import Any

from policydesk.config import Settings

logger = logging.getLogger("policydesk.tracing")


class Tracer:
    """Emits traces to Langfuse when configured; zero-overhead no-op otherwise."""

    def __init__(self, settings: Settings) -> None:
        self._client: Any = None
        secret = (
            settings.langfuse_secret_key.get_secret_value()
            if settings.langfuse_secret_key is not None
            else ""
        )
        if settings.langfuse_public_key.strip() and secret.strip():
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key.strip(),
                    secret_key=secret.strip(),
                    host=settings.langfuse_host,
                )
            except Exception:
                logger.warning("langfuse initialization failed; falling back to structured logs")
                self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def record_query(
        self,
        *,
        request_id: str,
        strategy: str,
        provider: str,
        question_preview: str,
        answer_preview: str,
        refused: bool,
        citation_count: int,
        latency_ms: float,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
    ) -> None:
        fields = {
            "request_id": request_id,
            "strategy": strategy,
            "provider": provider,
            "refused": refused,
            "citation_count": citation_count,
            "latency_ms": round(latency_ms, 1),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
        }
        logger.info("rag query", extra={"fields": fields})
        if self._client is None:
            return
        try:
            trace = self._client.trace(
                id=request_id,
                name="policydesk.ask",
                input={"question": question_preview, "strategy": strategy},
                output={"answer": answer_preview, "refused": refused},
                metadata=fields,
            )
            trace.generation(
                name="answer_generation",
                model=provider,
                usage={"input": tokens_in, "output": tokens_out, "total_cost": cost_usd},
            )
            # No flush here: the SDK batches events on a background thread, so a slow or
            # unreachable Langfuse never adds latency to /ask. shutdown() drains the queue.
        except Exception:
            logger.warning(
                "langfuse trace export failed", extra={"fields": {"request_id": request_id}}
            )

    def shutdown(self) -> None:
        """Flush queued traces on process exit; never raises."""
        if self._client is None:
            return
        try:
            self._client.shutdown()
        except Exception:
            logger.warning("langfuse shutdown failed; some traces may be lost")
