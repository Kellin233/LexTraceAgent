"""Session-scoped document storage and PostgreSQL retrieval indexes."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector


revision: str = "003_session_documents_retrieval"
down_revision: Union[str, None] = "002_add_message_count"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_search")

    op.create_table(
        "sessions",
        sa.Column("session_id", sa.String(128), primary_key=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="active"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_table(
        "documents",
        sa.Column("document_id", sa.String(128), primary_key=True),
        sa.Column("session_id", sa.String(128), sa.ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("file_name", sa.String(500), nullable=False),
        sa.Column("media_type", sa.String(160), nullable=False),
        sa.Column("extension", sa.String(16), nullable=False),
        sa.Column("size_bytes", sa.BigInteger, nullable=False),
        sa.Column("file_sha256", sa.String(64), nullable=False),
        sa.Column("storage_key", sa.Text, nullable=False),
        sa.Column("parsed_artifact_key", sa.Text, nullable=False, server_default=""),
        sa.Column("processing_status", sa.String(32), nullable=False, server_default="uploaded"),
        sa.Column("processing_stage", sa.String(32), nullable=False, server_default="stored"),
        sa.Column("parser_backend", sa.String(160), nullable=False, server_default="docling_v2"),
        sa.Column("parser_version", sa.String(160), nullable=False, server_default=""),
        sa.Column("embedding_model", sa.String(240), nullable=False, server_default="BAAI/bge-m3"),
        sa.Column("embedding_revision", sa.String(240), nullable=False, server_default=""),
        sa.Column("embedding_dimension", sa.Integer, nullable=False, server_default="1024"),
        sa.Column("chunk_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.UniqueConstraint("session_id", "file_sha256", name="uq_documents_session_sha256"),
    )
    op.create_index("ix_documents_session_status", "documents", ["session_id", "processing_status"])
    op.create_table(
        "document_chunks",
        sa.Column("chunk_id", sa.String(160), primary_key=True),
        sa.Column("document_id", sa.String(128), sa.ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_section_id", sa.String(160)),
        sa.Column("parent_section_id", sa.String(160)),
        sa.Column("chunk_type", sa.String(32), nullable=False),
        sa.Column("ordinal", sa.Integer, nullable=False),
        sa.Column("page_content", sa.Text, nullable=False),
        sa.Column("normalized_text", sa.Text, nullable=False),
        sa.Column("search_tokens", sa.Text, nullable=False),
        sa.Column("heading_path", sa.JSON, nullable=False, server_default="[]"),
        sa.Column("locator", sa.JSON, nullable=False, server_default="{}"),
        sa.Column("context_metadata", sa.JSON, nullable=False, server_default="{}"),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("embedding_model", sa.String(240), nullable=False),
        sa.Column("embedding_revision", sa.String(240), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.UniqueConstraint("document_id", "ordinal", name="uq_document_chunks_document_ordinal"),
    )
    op.create_index("ix_document_chunks_document_ordinal", "document_chunks", ["document_id", "ordinal"])
    op.execute("CREATE INDEX document_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX document_chunks_bm25 ON document_chunks USING bm25 (chunk_id, search_tokens) WITH (key_field='chunk_id')")

    op.create_table(
        "document_processing_jobs",
        sa.Column("job_id", sa.String(128), primary_key=True),
        sa.Column("document_id", sa.String(128), sa.ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("stage", sa.String(32), nullable=False, server_default="stored"),
        sa.Column("attempt_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error_code", sa.String(160), nullable=False, server_default=""),
        sa.Column("error_message", sa.Text, nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_table(
        "research_jobs",
        sa.Column("job_id", sa.String(128), primary_key=True),
        sa.Column("session_id", sa.String(128), sa.ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("instructions", sa.Text, nullable=False, server_default=""),
        sa.Column("agent_config", sa.JSON, nullable=False, server_default="{}"),
        sa.Column("search_config", sa.JSON, nullable=False, server_default="{}"),
        sa.Column("retrieval_mode", sa.String(16), nullable=False),
        sa.Column("scope_document_ids", sa.JSON, nullable=False, server_default="[]"),
        sa.Column("retrieval_snapshot", sa.JSON, nullable=False, server_default="[]"),
        sa.Column("result_json", sa.JSON, nullable=False, server_default="{}"),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("error_message", sa.Text, nullable=False, server_default=""),
        sa.Column("celery_task_id", sa.String(128), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("research_jobs")
    op.drop_table("document_processing_jobs")
    op.execute("DROP INDEX IF EXISTS document_chunks_bm25")
    op.execute("DROP INDEX IF EXISTS document_chunks_embedding_hnsw")
    op.drop_table("document_chunks")
    op.drop_index("ix_documents_session_status", table_name="documents")
    op.drop_table("documents")
    op.drop_table("sessions")
