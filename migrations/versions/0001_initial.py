"""Initial pgvector schema, FTS index, and least-privilege group roles.

Revision ID: 0001
Revises:
Create Date: 2026-12-12
"""

import os

import sqlalchemy as sa
from alembic import context, op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql as pg

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

CHUNKING_MODE = ("fixed", "section")
STRATEGY = ("fixed-vector", "section-vector", "section-hybrid")
QUERY_OUTCOME = ("ok", "refused", "error")


def _embedding_dimensions() -> int:
    attr = context.config.attributes.get("embedding_dimensions")
    if attr is not None:
        return int(attr)
    return int(os.environ.get("EMBEDDING_DIMENSIONS", "1536"))


def _enum(name: str, values: tuple[str, ...]) -> pg.ENUM:
    return pg.ENUM(*values, name=name, create_type=False)


def upgrade() -> None:
    dims = _embedding_dimensions()
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    for name, values in [
        ("chunking_mode", CHUNKING_MODE),
        ("strategy", STRATEGY),
        ("query_outcome", QUERY_OUTCOME),
    ]:
        pg.ENUM(*values, name=name).create(op.get_bind())

    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("source_id", sa.String(128), nullable=False, unique=True),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("content_type", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "chunks",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column(
            "document_id",
            sa.Integer(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunking_mode", _enum("chunking_mode", CHUNKING_MODE), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("section", sa.String(255), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(dims), nullable=False),
        sa.Column(
            "tsv",
            pg.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english', coalesce(section, '') || ' ' || content)", persisted=True
            ),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_chunks_doc_mode", "chunks", ["document_id", "chunking_mode"])
    op.execute("CREATE INDEX ix_chunks_tsv_gin ON chunks USING gin (tsv)")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
    )

    op.create_table(
        "query_log",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=False),
        sa.Column("strategy", _enum("strategy", STRATEGY), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("question_preview", sa.String(200), nullable=False),
        sa.Column("refused", sa.Boolean(), nullable=False),
        sa.Column("citation_count", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("tokens_in", sa.Integer(), nullable=False),
        sa.Column("tokens_out", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("outcome", _enum("query_outcome", QUERY_OUTCOME), nullable=False),
    )
    op.create_index("ix_query_log_at", "query_log", ["at"])

    op.create_table(
        "api_keys",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("key_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
    )

    # Least-privilege group roles (login users are added by bootstrap.ensure_login_roles).
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'askdocs_read') THEN
                CREATE ROLE askdocs_read NOLOGIN;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'askdocs_write') THEN
                CREATE ROLE askdocs_write NOLOGIN;
            END IF;
        END$$;
        """
    )
    op.execute("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC")
    op.execute("GRANT USAGE ON SCHEMA public TO askdocs_read, askdocs_write")
    op.execute("GRANT SELECT ON documents, chunks, api_keys TO askdocs_read")
    op.execute("GRANT INSERT ON query_log TO askdocs_read")
    op.execute("GRANT USAGE ON SEQUENCE query_log_id_seq TO askdocs_read")
    op.execute("GRANT askdocs_read TO askdocs_write")
    op.execute("GRANT INSERT, UPDATE, DELETE ON documents, chunks TO askdocs_write")
    op.execute("GRANT USAGE ON SEQUENCE documents_id_seq, chunks_id_seq TO askdocs_write")


def downgrade() -> None:
    op.drop_table("api_keys")
    op.drop_index("ix_query_log_at", table_name="query_log")
    op.drop_table("query_log")
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw")
    op.execute("DROP INDEX IF EXISTS ix_chunks_tsv_gin")
    op.drop_index("ix_chunks_doc_mode", table_name="chunks")
    op.drop_table("chunks")
    op.drop_table("documents")
    for name in ("query_outcome", "strategy", "chunking_mode"):
        pg.ENUM(name=name).drop(op.get_bind())
