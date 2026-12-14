"""Cold-start database bootstrap: wait, migrate, verify vector dim, roles, API key, seed corpus."""

import logging
from datetime import datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from tenacity import Retrying, stop_after_delay, wait_exponential

from policydesk.auth import create_api_key
from policydesk.config import Settings
from policydesk.db import make_admin_engine
from policydesk.ingest import ingest_directory
from policydesk.providers import build_providers

logger = logging.getLogger(__name__)


def _root() -> Path:
    for candidate in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (candidate / "alembic.ini").is_file():
            return candidate
    raise FileNotFoundError("alembic.ini not found next to src/ or in the working directory")


def migrate(settings: Settings) -> None:
    if settings.database_url_admin is None:
        raise SystemExit("DATABASE_URL_ADMIN is required to run migrations.")
    root = _root()
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "migrations"))
    config.attributes["url"] = settings.database_url_admin.get_secret_value()
    config.attributes["embedding_dimensions"] = settings.embedding_dimensions
    command.upgrade(config, "head")


def verify_embedding_dimensions(admin: Engine, expected: int) -> None:
    """Fail fast if an existing Postgres volume was created with a different vector dimension."""
    with admin.connect() as conn:
        row = conn.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "WHERE c.relname = 'chunks' AND a.attname = 'embedding' AND a.attnum > 0"
            )
        ).first()
    if row is None:
        return
    col_type = str(row[0])
    expected_type = f"vector({expected})"
    if col_type != expected_type:
        raise SystemExit(
            f"Database chunks.embedding is {col_type}, but EMBEDDING_DIMENSIONS={expected}. "
            "Reset the volume (docker compose down -v) before switching embedding models."
        )


def ensure_login_roles(admin: Engine, settings: Settings) -> None:
    """Create or update login users and grant membership in least-privilege group roles."""
    pairs = [
        (settings.database_url_read.get_secret_value(), "policydesk_read"),
        (settings.database_url_write.get_secret_value(), "policydesk_write"),
    ]
    raw = admin.raw_connection()
    conn = raw.driver_connection
    assert conn is not None  # noqa: S101
    try:
        with conn.cursor() as cur:
            for url_text, group in pairs:
                url = make_url(url_text)
                user, password = url.username, url.password
                if not user or not password:
                    raise SystemExit("Database URLs for the app roles need a user and password.")
                cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (user,))
                verb = "ALTER" if cur.fetchone() else "CREATE"
                cur.execute(
                    sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(
                        sql.SQL(verb), sql.Identifier(user), sql.Literal(password)
                    )
                )
                cur.execute(
                    sql.SQL("GRANT {} TO {}").format(sql.Identifier(group), sql.Identifier(user))
                )
        conn.commit()
    finally:
        raw.close()


def wait_for_db(url: str, timeout_s: int) -> None:
    engine = create_engine(url)
    try:
        for attempt in Retrying(
            stop=stop_after_delay(timeout_s),
            wait=wait_exponential(multiplier=0.25, max=2),
        ):
            with attempt, engine.connect() as conn:
                conn.execute(text("SELECT 1"))
    except Exception:
        raise SystemExit(f"database not reachable after {timeout_s} s") from None
    finally:
        engine.dispose()


def run_bootstrap(settings: Settings, now: datetime) -> None:
    """Idempotent cold-start sequence: wait, migrate, verify dims, roles, API key, seed corpus."""
    if settings.database_url_admin is None:
        raise SystemExit("DATABASE_URL_ADMIN is required to run bootstrap.")
    wait_for_db(settings.database_url_admin.get_secret_value(), settings.db_wait_timeout_seconds)
    logger.info("database reachable")
    migrate(settings)
    logger.info("migrations applied")
    admin = make_admin_engine(settings)
    try:
        verify_embedding_dimensions(admin, settings.embedding_dimensions)
        ensure_login_roles(admin, settings)
        logger.info("login roles ready")
        embedder, _ = build_providers(settings)
        corpus_dir = _root() / "data" / "corpus"
        with Session(admin) as session, session.begin():
            if settings.bootstrap_api_key is not None:
                create_api_key(
                    session,
                    settings.bootstrap_api_key_name,
                    now,
                    key=settings.bootstrap_api_key.get_secret_value(),
                )
                logger.info("bootstrap API key registered as %s", settings.bootstrap_api_key_name)
            if corpus_dir.is_dir():
                results = ingest_directory(session, embedder, corpus_dir, now)
                created = sum(1 for r in results if r.status == "created")
                updated = sum(1 for r in results if r.status == "updated")
                unchanged = sum(1 for r in results if r.status == "unchanged")
                logger.info(
                    "corpus synced: created=%d updated=%d unchanged=%d",
                    created,
                    updated,
                    unchanged,
                )
    finally:
        admin.dispose()
