from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.sql import func
from ..config import Base


class DocumentProcessingJob(Base):
    __tablename__ = "document_processing_jobs"
    job_id = Column(String(128), primary_key=True)
    document_id = Column(String(128), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String(32), nullable=False, server_default="pending")
    stage = Column(String(32), nullable=False, server_default="stored")
    attempt_count = Column(Integer, nullable=False, server_default="0")
    error_code = Column(String(160), nullable=False, server_default="")
    error_message = Column(Text, nullable=False, server_default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ResearchJob(Base):
    __tablename__ = "research_jobs"
    job_id = Column(String(128), primary_key=True)
    session_id = Column(String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    question = Column(Text, nullable=False)
    instructions = Column(Text, nullable=False, server_default="")
    agent_config = Column(JSON, nullable=False, server_default="{}")
    search_config = Column(JSON, nullable=False, server_default="{}")
    retrieval_mode = Column(String(16), nullable=False)
    context_mode = Column(String(32), nullable=False, server_default="retrieval")
    context_limit_chars = Column(Integer, nullable=False, server_default="0")
    scope_document_ids = Column(JSON, nullable=False, server_default="[]")
    retrieval_snapshot = Column(JSON, nullable=False, server_default="[]")
    result_json = Column(JSON, nullable=False, server_default="{}")
    status = Column(String(32), nullable=False, server_default="pending")
    error_message = Column(Text, nullable=False, server_default="")
    celery_task_id = Column(String(128), nullable=False, server_default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
