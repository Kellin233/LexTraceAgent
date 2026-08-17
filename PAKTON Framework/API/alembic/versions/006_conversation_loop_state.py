"""Persist durable Loop snapshots for cross-request conversation recovery."""

from alembic import op
import sqlalchemy as sa

revision = "006_conversation_loop_state"
down_revision = "005_direct_context_research"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversation_states",
        sa.Column("state_id", sa.String(length=64), nullable=False),
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("owner_email", sa.String(length=255), nullable=True),
        sa.Column("state_json", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
        sa.Column("state_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="active"),
        sa.Column("last_job_id", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.session_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("state_id"),
        sa.UniqueConstraint("thread_id", "session_id", "owner_email", name="uq_conversation_state_scope"),
    )
    op.create_index("ix_conversation_states_session_id", "conversation_states", ["session_id"])
    op.create_index("ix_conversation_states_owner_email", "conversation_states", ["owner_email"])


def downgrade() -> None:
    op.drop_index("ix_conversation_states_owner_email", table_name="conversation_states")
    op.drop_index("ix_conversation_states_session_id", table_name="conversation_states")
    op.drop_table("conversation_states")
