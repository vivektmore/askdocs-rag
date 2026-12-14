"""SQLAlchemy 2.0 engines and ORM models for Postgres + pgvector."""

from dataclasses import dataclass
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Computed,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Identity,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.dialects import postgresql as pg
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from policydesk.config import Settings
from policydesk.models import ChunkingMode, QueryOutcome, Strategy


def _vals(enum_cls: type[ChunkingMode] | type[Strategy] | type[QueryOutcome]) -> list[str]:
    return [member.value for member in enum_cls]


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    source_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    content_type: Mapped[str] = mapped_column(String(64), nullable=False, default="text/markdown")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunking_mode: Mapped[ChunkingMode] = mapped_column(
        pg.ENUM(ChunkingMode, name="chunking_mode", create_type=False, values_callable=_vals),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(), nullable=False)
    tsv: Mapped[str] = mapped_column(
        pg.TSVECTOR,
        Computed("to_tsvector('english', coalesce(section, '') || ' ' || content)", persisted=True),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class QueryLog(Base):
    __tablename__ = "query_log"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy: Mapped[Strategy] = mapped_column(
        pg.ENUM(Strategy, name="strategy", create_type=False, values_callable=_vals),
        nullable=False,
    )
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    question_preview: Mapped[str] = mapped_column(String(200), nullable=False)
    refused: Mapped[bool] = mapped_column(Boolean, nullable=False)
    citation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    tokens_in: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_out: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    outcome: Mapped[QueryOutcome] = mapped_column(
        pg.ENUM(QueryOutcome, name="query_outcome", create_type=False, values_callable=_vals),
        nullable=False,
    )


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


@dataclass(frozen=True)
class Engines:
    read: Engine
    write: Engine

    def dispose(self) -> None:
        self.read.dispose()
        self.write.dispose()


def _make_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5})


def make_engines(settings: Settings) -> Engines:
    return Engines(
        read=_make_engine(settings.database_url_read.get_secret_value()),
        write=_make_engine(settings.database_url_write.get_secret_value()),
    )


def make_admin_engine(settings: Settings) -> Engine:
    if settings.database_url_admin is None:
        raise SystemExit("DATABASE_URL_ADMIN is required for administrative commands.")
    return _make_engine(settings.database_url_admin.get_secret_value())
