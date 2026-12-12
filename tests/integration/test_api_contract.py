"""HTTP contract tests for FastAPI routes, auth, rate limiting, and error mapping."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from askdocs.api import build_app
from askdocs.auth import RateLimiter
from askdocs.db import Engines
from askdocs.errors import ConflictError, NotFoundError, ProviderError
from askdocs.models import AskResponse, Citation, DocumentOut, IngestResult, Strategy
from askdocs.providers import FakeEmbedder, FakeLLMProvider
from tests.conftest import make_test_settings


def _mock_engines(*, healthy: bool = True) -> Engines:
    read = MagicMock()
    write = MagicMock()
    if healthy:
        conn = MagicMock()
        read.connect.return_value.__enter__.return_value = conn
    else:
        read.connect.side_effect = RuntimeError("db down")
    return Engines(read=read, write=write)


def test_index_and_health_endpoints() -> None:
    cfg = make_test_settings()
    app = build_app(cfg, _mock_engines(healthy=True))
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert "Swanvik Property Management" in root.text

    ok = client.get("/health")
    assert ok.status_code == 200
    assert ok.json() == {"status": "ok", "provider": "fake"}

    down = TestClient(build_app(cfg, _mock_engines(healthy=False))).get("/health")
    assert down.status_code == 503
    assert down.json() == {"status": "unavailable"}


def test_ask_endpoint_success_rate_limit_and_provider_error() -> None:
    cfg = make_test_settings()
    engines = _mock_engines()
    app = build_app(
        cfg,
        engines,
        embedder=FakeEmbedder(64),
        llm=FakeLLMProvider(),
        limiter=RateLimiter(limit_per_minute=2),
    )
    client = TestClient(app)

    fake_answer = AskResponse(
        request_id="req-123",
        answer="Quiet hours are 10:00 PM to 7:00 AM.",
        refused=False,
        refusal_reason=None,
        strategy=Strategy.SECTION_HYBRID,
        provider="fake",
        citations=[
            Citation(
                chunk_id=1,
                source_id="01-tenant-handbook",
                title="Tenant Handbook",
                section="Quiet Hours",
                excerpt="Quiet hours are 10:00 PM to 7:00 AM.",
                score=0.88,
            )
        ],
        latency_ms=3.5,
        tokens_in=40,
        tokens_out=12,
        cost_usd=0.0,
    )

    with (
        patch("askdocs.api.Session"),
        patch("askdocs.api.answer_question", return_value=fake_answer),
    ):
        r1 = client.post("/ask", json={"question": "What are quiet hours?"})
        assert r1.status_code == 200
        assert r1.headers["X-Request-ID"] == "req-123"
        assert r1.json()["citations"][0]["source_id"] == "01-tenant-handbook"

        r2 = client.post("/ask", json={"question": "What are quiet hours?"})
        assert r2.status_code == 200

        # 3rd request within 1 minute hits 429
        r3 = client.post("/ask", json={"question": "What are quiet hours?"})
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers

    # ProviderError maps to 503
    app_err = build_app(cfg, engines, limiter=RateLimiter(limit_per_minute=10))
    err_client = TestClient(app_err)
    with (
        patch("askdocs.api.Session"),
        patch("askdocs.api.answer_question", side_effect=ProviderError("upstream timeout")),
    ):
        r_err = err_client.post("/ask", json={"question": "What are quiet hours?"})
        assert r_err.status_code == 503
        assert "upstream timeout" in r_err.json()["error"]


def test_documents_crud_auth_and_upload_validation() -> None:
    cfg = make_test_settings(max_upload_bytes=1024)
    app = build_app(cfg, _mock_engines())
    client = TestClient(app)

    now = datetime(2026, 12, 12, tzinfo=UTC)
    docs = [
        DocumentOut(
            source_id="01-tenant-handbook",
            title="Tenant Handbook",
            content_type="text/markdown",
            fixed_chunks=4,
            section_chunks=5,
            updated_at=now,
        )
    ]
    with patch("askdocs.api.Session"), patch("askdocs.api.list_documents", return_value=docs):
        res = client.get("/documents")
        assert res.status_code == 200
        assert len(res.json()["documents"]) == 1

    # Missing Bearer key -> 401
    unauth = client.post(
        "/documents",
        json={"source_id": "new-doc", "title": "New", "content": "# New\nBody"},
    )
    assert unauth.status_code == 401
    assert unauth.headers["WWW-Authenticate"] == "Bearer"

    # Authorized JSON ingest -> 200
    ingest_res = IngestResult(
        source_id="new-doc", status="created", fixed_chunks=1, section_chunks=1
    )
    with (
        patch("askdocs.api.Session"),
        patch("askdocs.api.verify_api_key", return_value="admin"),
        patch("askdocs.api.ingest_document", return_value=ingest_res),
    ):
        ok = client.post(
            "/documents",
            headers={"Authorization": "Bearer valid-key"},
            json={"source_id": "new-doc", "title": "New", "content": "# New\nBody"},
        )
        assert ok.status_code == 200
        assert ok.json()["status"] == "created"

        # Multipart Markdown upload -> 200
        up = client.post(
            "/documents/upload",
            headers={"Authorization": "Bearer valid-key"},
            data={"source_id": "policy-addendum"},
            files={"file": ("addendum.md", b"# Addendum\nClause text.", "text/markdown")},
        )
        assert up.status_code == 200

        # Invalid slug -> 422
        bad_slug = client.post(
            "/documents/upload",
            headers={"Authorization": "Bearer valid-key"},
            data={"source_id": "BAD SLUG!"},
            files={"file": ("a.md", b"hello", "text/markdown")},
        )
        assert bad_slug.status_code == 422

        # Oversized file -> 422
        too_big = client.post(
            "/documents/upload",
            headers={"Authorization": "Bearer valid-key"},
            data={"source_id": "big-doc"},
            files={"file": ("big.md", b"x" * 2048, "text/markdown")},
        )
        assert too_big.status_code == 422

        # Invalid PDF -> 422
        bad_pdf = client.post(
            "/documents/upload",
            headers={"Authorization": "Bearer valid-key"},
            data={"source_id": "bad-pdf"},
            files={"file": ("scan.pdf", b"not-pdf", "application/pdf")},
        )
        assert bad_pdf.status_code == 422

    # DELETE 204, 404, 409
    with (
        patch("askdocs.api.Session"),
        patch("askdocs.api.verify_api_key", return_value="admin"),
        patch("askdocs.api.delete_document", return_value=None),
    ):
        d_ok = client.delete("/documents/new-doc", headers={"Authorization": "Bearer valid-key"})
        assert d_ok.status_code == 204

    with (
        patch("askdocs.api.Session"),
        patch("askdocs.api.verify_api_key", return_value="admin"),
        patch("askdocs.api.delete_document", side_effect=NotFoundError("missing")),
    ):
        d_404 = client.delete("/documents/nope", headers={"Authorization": "Bearer valid-key"})
        assert d_404.status_code == 404

    with (
        patch("askdocs.api.Session"),
        patch("askdocs.api.verify_api_key", return_value="admin"),
        patch("askdocs.api.delete_document", side_effect=ConflictError("conflict")),
    ):
        d_409 = client.delete("/documents/busy", headers={"Authorization": "Bearer valid-key"})
        assert d_409.status_code == 409
