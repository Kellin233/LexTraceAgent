"""Persist the request options required by frozen research jobs."""

from alembic import op


revision = "004_research_job_options"
down_revision = "003_session_documents_retrieval"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 003 in older deployments created research_jobs without request options.
    op.execute("ALTER TABLE research_jobs ADD COLUMN IF NOT EXISTS instructions TEXT NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE research_jobs ADD COLUMN IF NOT EXISTS agent_config JSONB NOT NULL DEFAULT '{}'::jsonb")
    op.execute("ALTER TABLE research_jobs ADD COLUMN IF NOT EXISTS search_config JSONB NOT NULL DEFAULT '{}'::jsonb")


def downgrade() -> None:
    op.execute("ALTER TABLE research_jobs DROP COLUMN IF EXISTS search_config")
    op.execute("ALTER TABLE research_jobs DROP COLUMN IF EXISTS agent_config")
    op.execute("ALTER TABLE research_jobs DROP COLUMN IF EXISTS instructions")
