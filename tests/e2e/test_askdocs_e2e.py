"""End-to-end smoke tests against a live docker compose stack."""

from __future__ import annotations

import os

import httpx
import pytest

pytestmark = pytest.mark.e2e

BASE_URL = os.environ.get("ASKDOCS_E2E_URL", "http://127.0.0.1:8000")


def test_live_stack_health_documents_and_ask() -> None:
    health = httpx.get(f"{BASE_URL}/health", timeout=10.0)
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    docs = httpx.get(f"{BASE_URL}/documents", timeout=10.0)
    assert docs.status_code == 200
    assert len(docs.json()["documents"]) >= 8

    answered = httpx.post(
        f"{BASE_URL}/ask",
        json={"question": "What are the quiet hours?", "strategy": "section-hybrid"},
        timeout=30.0,
    )
    assert answered.status_code == 200
    body = answered.json()
    assert body["refused"] is False
    assert len(body["citations"]) >= 1

    refused = httpx.post(
        f"{BASE_URL}/ask",
        json={
            "question": "What is the cryptocurrency staking yield for Swanvik residents?",
            "strategy": "section-hybrid",
        },
        timeout=30.0,
    )
    assert refused.status_code == 200
    assert refused.json()["refused"] is True
    assert refused.json()["citations"] == []
