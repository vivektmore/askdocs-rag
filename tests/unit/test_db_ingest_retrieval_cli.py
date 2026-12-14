"""Unit tests with mocked SQLAlchemy sessions for auth, ingest, retrieval, bootstrap, and CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from policydesk.auth import create_api_key, verify_api_key
from policydesk.bootstrap import ensure_login_roles, run_bootstrap, verify_embedding_dimensions
from policydesk.cli import main
from policydesk.db import ApiKey, Document, Engines
from policydesk.errors import ConflictError, NotFoundError, ValidationError
from policydesk.ingest import delete_document, ingest_directory, ingest_document, list_documents
from policydesk.models import ChunkingMode, IngestResult, Strategy
from policydesk.providers import FakeEmbedder
from policydesk.retrieval import HybridRRFRetriever, VectorRetriever, _fts_query_text, retriever_for
from tests.conftest import make_test_settings


def test_auth_create_and_verify_api_key_mocked_session() -> None:
    now = datetime(2026, 12, 12, tzinfo=UTC)
    session = MagicMock()
    session.scalars.return_value.first.return_value = None

    key = create_api_key(session, "ops-bot", now)
    assert key.startswith("pdk_")
    session.add.assert_called_once()

    # Existing key with same name is idempotent
    existing = ApiKey(name="ops-bot", key_hash="h", created_at=now, revoked_at=None)
    session.scalars.return_value.first.return_value = existing
    same = create_api_key(session, "ops-bot", now, key="pdk_fixed")
    assert same == "pdk_fixed"

    # Existing key with different name raises ConflictError
    with pytest.raises(ConflictError):
        create_api_key(session, "other-bot", now, key="pdk_fixed")

    assert verify_api_key(session, "pdk_fixed") == "ops-bot"
    session.scalars.return_value.first.return_value = None
    assert verify_api_key(session, "pdk_missing") is None


def test_ingest_document_lifecycle_and_delete_mocked_session(tmp_path: Path) -> None:
    now = datetime(2026, 12, 12, tzinfo=UTC)
    embedder = FakeEmbedder(32)
    session = MagicMock()

    # Empty content raises ValidationError
    with pytest.raises(ValidationError):
        ingest_document(
            session,
            embedder,
            source_id="empty",
            title="Empty",
            content="   ",
            content_type="text/markdown",
            now=now,
        )

    # Create new doc
    session.scalars.return_value.one_or_none.return_value = None
    res_new = ingest_document(
        session,
        embedder,
        source_id="doc-1",
        title="Doc 1",
        content="# Doc 1\n\nQuiet hours start at 10 PM.",
        content_type="text/markdown",
        now=now,
    )
    assert res_new.status == "created"
    assert res_new.fixed_chunks >= 1
    assert res_new.section_chunks >= 1

    # Unchanged doc
    existing = Document(
        id=1,
        source_id="doc-1",
        title="Doc 1",
        content_sha256="same",
        content_type="text/markdown",
        created_at=now,
        updated_at=now,
    )
    with patch("policydesk.ingest.sha256_text", return_value="same"):
        session.scalars.return_value.one_or_none.return_value = existing
        session.execute.return_value.all.return_value = [
            (ChunkingMode.FIXED, 2),
            (ChunkingMode.SECTION, 3),
        ]
        res_same = ingest_document(
            session,
            embedder,
            source_id="doc-1",
            title="Doc 1",
            content="# Doc 1\n\nQuiet hours start at 10 PM.",
            content_type="text/markdown",
            now=now,
        )
    assert res_same.status == "unchanged"
    assert res_same.fixed_chunks == 2
    assert res_same.section_chunks == 3

    # Updated doc
    session.scalars.return_value.one_or_none.return_value = existing
    res_upd = ingest_document(
        session,
        embedder,
        source_id="doc-1",
        title="Doc 1 Updated",
        content="# Doc 1 Updated\n\nQuiet hours start at 11 PM.",
        content_type="text/markdown",
        now=now,
    )
    assert res_upd.status == "updated"

    # list_documents
    session.scalars.return_value.all.return_value = [existing]
    session.execute.return_value.all.return_value = [
        (1, ChunkingMode.FIXED, 2),
        (1, ChunkingMode.SECTION, 3),
    ]
    listed = list_documents(session)
    assert len(listed) == 1
    assert listed[0].source_id == "doc-1"
    assert listed[0].fixed_chunks == 2
    assert listed[0].section_chunks == 3

    # delete_document found & not found
    session.scalars.return_value.one_or_none.return_value = existing
    delete_document(session, "doc-1")
    session.scalars.return_value.one_or_none.return_value = None
    with pytest.raises(NotFoundError):
        delete_document(session, "missing")

    # ingest_directory
    (tmp_path / "a.md").write_text("# Policy A\nBody text.", encoding="utf-8")
    session.scalars.return_value.one_or_none.return_value = None
    results = ingest_directory(session, embedder, tmp_path, now)
    assert len(results) == 1
    assert results[0].source_id == "a"


def test_retrievers_factory_and_sql_mapping() -> None:
    assert isinstance(retriever_for(Strategy.FIXED_VECTOR), VectorRetriever)
    assert isinstance(retriever_for(Strategy.SECTION_VECTOR), VectorRetriever)
    assert isinstance(retriever_for(Strategy.SECTION_HYBRID), HybridRRFRetriever)

    chunk = SimpleNamespace(
        id=1,
        section="Quiet Hours",
        content="Quiet hours are 10 PM to 7 AM.",
    )
    doc = SimpleNamespace(source_id="01-tenant-handbook", title="Tenant Handbook")
    session = MagicMock()
    session.execute.return_value.all.return_value = [(chunk, doc, 0.82)]

    vec_hits = VectorRetriever().retrieve(
        session,
        question="quiet hours",
        query_vector=[0.1, 0.2],
        chunking_mode=ChunkingMode.SECTION,
        top_k=5,
    )
    assert len(vec_hits) == 1
    assert vec_hits[0].vector_score == pytest.approx(0.82)

    session.execute.return_value.all.side_effect = [
        [(chunk, doc, 0.82)],
        [(chunk, doc, 0.82, 0.45)],
    ]
    hyb_hits = HybridRRFRetriever(rrf_k=60).retrieve(
        session,
        question="quiet hours",
        query_vector=[0.1, 0.2],
        chunking_mode=ChunkingMode.SECTION,
        top_k=5,
    )
    assert len(hyb_hits) == 1
    assert hyb_hits[0].chunk_id == 1

    assert _fts_query_text("What are the quiet hours?") == "what OR are OR the OR quiet OR hours"
    assert _fts_query_text("??? and or not") is None

    session.execute.return_value.all.side_effect = [[(chunk, doc, 0.82)]]
    punct_hits = HybridRRFRetriever(rrf_k=60).retrieve(
        session,
        question="???",
        query_vector=[0.1, 0.2],
        chunking_mode=ChunkingMode.SECTION,
        top_k=5,
    )
    assert len(punct_hits) == 1


def test_bootstrap_helpers_and_cli_subcommands(tmp_path: Path) -> None:
    cfg = make_test_settings(embedding_dimensions=1536)
    admin = MagicMock()
    conn = admin.connect.return_value.__enter__.return_value
    conn.execute.return_value.first.return_value = ("vector(1536)",)
    verify_embedding_dimensions(admin, 1536)

    conn.execute.return_value.first.return_value = ("vector(768)",)
    with pytest.raises(SystemExit, match="EMBEDDING_DIMENSIONS"):
        verify_embedding_dimensions(admin, 1536)

    begin_conn = admin.begin.return_value.__enter__.return_value
    begin_conn.execute.return_value.scalar_one_or_none.return_value = None
    ensure_login_roles(admin, cfg)

    now = datetime(2026, 12, 12, tzinfo=UTC)
    mock_engines = Engines(read=MagicMock(), write=MagicMock())
    with (
        patch("policydesk.bootstrap.wait_for_db"),
        patch("policydesk.bootstrap.migrate"),
        patch("policydesk.bootstrap.make_admin_engine", return_value=admin),
        patch("policydesk.bootstrap.verify_embedding_dimensions"),
        patch("policydesk.bootstrap.ensure_login_roles"),
        patch("policydesk.bootstrap.Session"),
        patch("policydesk.bootstrap.create_api_key"),
        patch(
            "policydesk.bootstrap.ingest_directory",
            return_value=[
                IngestResult(source_id="01", status="created", fixed_chunks=1, section_chunks=1)
            ],
        ),
    ):
        run_bootstrap(cfg, now)

    # CLI create-key, ingest, serve, and invalid strategy
    with (
        patch("policydesk.cli.load_settings", return_value=cfg),
        patch("policydesk.cli.make_admin_engine", return_value=admin),
        patch("policydesk.cli.Session"),
        patch("policydesk.cli.create_api_key", return_value="pdk_newkey"),
    ):
        main(["create-key", "--name", "cli-test"])

    doc_file = tmp_path / "sample.md"
    doc_file.write_text("# Sample\nContent", encoding="utf-8")
    with (
        patch("policydesk.cli.load_settings", return_value=cfg),
        patch("policydesk.cli.make_engines", return_value=mock_engines),
        patch("policydesk.cli.Session"),
        patch(
            "policydesk.cli.ingest_document",
            return_value=IngestResult(
                source_id="sample", status="created", fixed_chunks=1, section_chunks=1
            ),
        ),
    ):
        main(["ingest", str(doc_file)])

    with (
        patch("policydesk.cli.load_settings", return_value=cfg),
        patch("policydesk.cli.make_engines", return_value=mock_engines),
        patch("policydesk.cli.uvicorn.run") as mock_uvicorn,
    ):
        main(["serve"])
    mock_uvicorn.assert_called_once()
    assert mock_uvicorn.call_args.kwargs["proxy_headers"] is False

    with pytest.raises(SystemExit):
        main(["eval", "--strategies", "invalid-strategy"])


def test_ingest_create_race_is_a_conflict_not_a_crash() -> None:
    from sqlalchemy.exc import IntegrityError

    session = MagicMock()
    session.scalars.return_value.one_or_none.return_value = None
    session.flush.side_effect = IntegrityError("INSERT", {}, Exception("duplicate key"))
    with pytest.raises(ConflictError, match="another request"):
        ingest_document(
            session,
            FakeEmbedder(32),
            source_id="doc-race",
            title="Race",
            content="# Race\n\nQuiet hours start at 10 PM.",
            content_type="text/markdown",
            now=datetime(2026, 12, 12, tzinfo=UTC),
        )


def test_cli_ingest_rejects_file_name_that_is_not_a_valid_source_id(tmp_path: Path) -> None:
    doc_file = tmp_path / ("x" * 140 + ".md")
    doc_file.write_text("# Long\nContent", encoding="utf-8")
    with (
        patch("policydesk.cli.load_settings", return_value=make_test_settings()),
        pytest.raises(SystemExit, match="invalid source id"),
    ):
        main(["ingest", str(doc_file)])
