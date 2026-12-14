"""End-to-end smoke tests against a live docker compose stack."""

from __future__ import annotations

import os

import httpx
import pytest

pytestmark = pytest.mark.e2e

BASE_URL = os.environ.get("POLICYDESK_URL", "http://127.0.0.1:8000")
API_KEY = os.environ.get("POLICYDESK_API_KEY", "")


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


@pytest.mark.skipif(not API_KEY, reason="POLICYDESK_API_KEY not set")
def test_live_stack_authenticated_ingest_and_delete() -> None:
    doc = {
        "source_id": "e2e-bike-storage",
        "title": "Bike Storage",
        "content": "# Bike Storage\n\nBikes may be stored in the basement bike room at no charge.",
    }
    unauthenticated = httpx.post(f"{BASE_URL}/documents", json=doc, timeout=10.0)
    assert unauthenticated.status_code == 401

    headers = {"Authorization": f"Bearer {API_KEY}"}
    created = httpx.post(f"{BASE_URL}/documents", json=doc, headers=headers, timeout=30.0)
    assert created.status_code == 200
    assert created.json()["status"] in {"created", "updated", "unchanged"}
    listed = httpx.get(f"{BASE_URL}/documents", timeout=10.0).json()["documents"]
    assert any(d["source_id"] == "e2e-bike-storage" for d in listed)

    deleted = httpx.delete(f"{BASE_URL}/documents/e2e-bike-storage", headers=headers, timeout=10.0)
    assert deleted.status_code == 204
