"""Alembic environment for Swanvik Policy Desk."""

from alembic import context
from sqlalchemy import create_engine

from policydesk.config import load_settings

config = context.config


def _url() -> str:
    explicit = config.attributes.get("url")
    if explicit:
        return str(explicit)
    admin = load_settings().database_url_admin
    if admin is None:
        raise SystemExit("DATABASE_URL_ADMIN is required to run migrations.")
    return admin.get_secret_value()


engine = create_engine(_url())
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=None)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
