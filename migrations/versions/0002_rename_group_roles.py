"""Rename the least-privilege group roles to match the product name.

Grants and memberships follow a renamed role, so nothing else changes.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-14
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

_UPGRADE = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'askdocs_read') THEN
        ALTER ROLE askdocs_read RENAME TO policydesk_read;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'askdocs_write') THEN
        ALTER ROLE askdocs_write RENAME TO policydesk_write;
    END IF;
END$$;
"""

_DOWNGRADE = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'policydesk_read') THEN
        ALTER ROLE policydesk_read RENAME TO askdocs_read;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'policydesk_write') THEN
        ALTER ROLE policydesk_write RENAME TO askdocs_write;
    END IF;
END$$;
"""


def upgrade() -> None:
    op.execute(_UPGRADE)


def downgrade() -> None:
    op.execute(_DOWNGRADE)
