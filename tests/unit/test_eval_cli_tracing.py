"""Unit tests for eval_runner formatting/persistence, Tracer, and CLI helpers."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from policydesk.cli import JsonFormatter, configure_logging, main
from policydesk.config import Settings
from policydesk.eval_runner import (
    StrategySummary,
    format_markdown_table,
    load_eval_dataset,
    save_results,
)
from policydesk.tracing import Tracer
from tests.conftest import EVAL_DATASET_PATH, make_test_settings


def test_eval_dataset_structure_and_formatting(tmp_path: Path, now_utc: datetime) -> None:
    items = load_eval_dataset(EVAL_DATASET_PATH)
    assert len(items) == 40
    answerable = [i for i in items if not i.should_refuse]
    unanswerable = [i for i in items if i.should_refuse]
    assert len(answerable) == 30
    assert len(unanswerable) == 10
    assert all(len(i.expected_sources) >= 1 for i in answerable)
    assert all(len(i.expected_sources) == 0 for i in unanswerable)

    summary = StrategySummary(
        strategy="section-hybrid",
        provider="fake",
        retrieval_recall_at_k=0.933,
        citation_recall=0.9,
        false_refusal_rate=0.033,
        refusal_accuracy=1.0,
        invalid_citation_rate=0.0,
        faithfulness=0.95,
        answer_relevancy=0.92,
        context_recall=0.94,
        ragas_rows_failed=2,
        median_latency_ms=4.2,
        avg_cost_usd=0.0,
        total_questions=40,
    )
    table = format_markdown_table([summary])
    assert "| `section-hybrid` |" in table
    assert "93.3%" in table
    assert "0.95" in table
    assert "(2 rows failed)" in table

    out_path = tmp_path / "results.json"
    save_results(out_path, [summary], now_utc)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["results"][0]["strategy"] == "section-hybrid"


def test_tracer_noop_and_langfuse_enabled(settings: Settings) -> None:
    noop = Tracer(settings)
    assert noop.enabled is False
    noop.record_query(
        request_id="req-1",
        strategy="section-hybrid",
        provider="fake",
        question_preview="q",
        answer_preview="a",
        refused=False,
        citation_count=1,
        latency_ms=5.0,
        tokens_in=10,
        tokens_out=5,
        cost_usd=0.0,
    )

    cfg = make_test_settings(
        langfuse_public_key="pk-test",
        langfuse_secret_key=SecretStr("sk-test"),
    )
    mock_client = MagicMock()
    with patch("langfuse.Langfuse", return_value=mock_client):
        tracer = Tracer(cfg)
        assert tracer.enabled is True
        tracer.record_query(
            request_id="req-2",
            strategy="section-hybrid",
            provider="fake",
            question_preview="q",
            answer_preview="a",
            refused=False,
            citation_count=1,
            latency_ms=5.0,
            tokens_in=10,
            tokens_out=5,
            cost_usd=0.0,
        )
    mock_client.trace.assert_called_once()
    # Exports are batched in the SDK's background thread: no blocking flush per request.
    mock_client.flush.assert_not_called()
    tracer.shutdown()
    mock_client.shutdown.assert_called_once()
    noop.shutdown()


def test_tracer_shutdown_swallows_export_errors() -> None:
    cfg = make_test_settings(
        langfuse_public_key="pk-test",
        langfuse_secret_key=SecretStr("sk-test"),
    )
    mock_client = MagicMock()
    mock_client.shutdown.side_effect = RuntimeError("langfuse down")
    with patch("langfuse.Langfuse", return_value=mock_client):
        tracer = Tracer(cfg)
    tracer.shutdown()


def test_json_formatter_and_cli_bootstrap_dispatch(caplog: pytest.LogCaptureFixture) -> None:
    del caplog
    configure_logging("INFO")
    fmt = JsonFormatter()
    rec = logging.LogRecord("policydesk.test", logging.INFO, __file__, 1, "hello", (), None)
    rec.fields = {"request_id": "abc"}
    payload = json.loads(fmt.format(rec))
    assert payload["message"] == "hello"
    assert payload["request_id"] == "abc"

    cfg = make_test_settings()
    with (
        patch("policydesk.cli.load_settings", return_value=cfg),
        patch("policydesk.cli.run_bootstrap") as mock_boot,
    ):
        main(["bootstrap"])
    mock_boot.assert_called_once()


def test_app_shutdown_flushes_tracer() -> None:
    from fastapi.testclient import TestClient

    from policydesk.api import build_app
    from policydesk.db import Engines

    tracer = MagicMock()
    app = build_app(
        make_test_settings(), Engines(read=MagicMock(), write=MagicMock()), tracer=tracer
    )
    with TestClient(app):
        tracer.shutdown.assert_not_called()
    tracer.shutdown.assert_called_once()
