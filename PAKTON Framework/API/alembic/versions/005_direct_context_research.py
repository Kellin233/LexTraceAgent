"""Persist full-document context settings for ablation jobs."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "005_direct_context_research"
down_revision: Union[str, None] = "004_research_job_options"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "research_jobs",
        sa.Column("context_mode", sa.String(32), nullable=False, server_default="retrieval"),
    )
    op.add_column(
        "research_jobs",
        sa.Column("context_limit_chars", sa.Integer, nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("research_jobs", "context_limit_chars")
    op.drop_column("research_jobs", "context_mode")
