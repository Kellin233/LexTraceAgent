from sqlalchemy import BigInteger, Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from ..config import Base


class StoredDocument(Base):
    __tablename__ = "documents"
    document_id = Column(String(128), primary_key=True)
    session_id = Column(String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(500), nullable=False)
    file_name = Column(String(500), nullable=False)
    media_type = Column(String(160), nullable=False)
    extension = Column(String(16), nullable=False)
    size_bytes = Column(BigInteger, nullable=False)
    file_sha256 = Column(String(64), nullable=False)
    storage_key = Column(Text, nullable=False)
    parsed_artifact_key = Column(Text, nullable=False, server_default="")
    processing_status = Column(String(32), nullable=False, server_default="uploaded", index=True)
    processing_stage = Column(String(32), nullable=False, server_default="stored")
    parser_backend = Column(String(160), nullable=False, server_default="docling_v2")
    parser_version = Column(String(160), nullable=False, server_default="")
    embedding_model = Column(String(240), nullable=False, server_default="BAAI/bge-m3")
    embedding_revision = Column(String(240), nullable=False, server_default="")
    embedding_dimension = Column(Integer, nullable=False, server_default="1024")
    chunk_count = Column(Integer, nullable=False, server_default="0")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class StoredChunk(Base):
    __tablename__ = "document_chunks"
    chunk_id = Column(String(160), primary_key=True)
    document_id = Column(String(128), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False, index=True)
    source_section_id = Column(String(160))
    parent_section_id = Column(String(160))
    chunk_type = Column(String(32), nullable=False)
    ordinal = Column(Integer, nullable=False)
    page_content = Column(Text, nullable=False)
    normalized_text = Column(Text, nullable=False)
    search_tokens = Column(Text, nullable=False)
    heading_path = Column(JSON, nullable=False, server_default="[]")
    locator = Column(JSON, nullable=False, server_default="{}")
    context_metadata = Column(JSON, nullable=False, server_default="{}")
    content_sha256 = Column(String(64), nullable=False)
    embedding_model = Column(String(240), nullable=False)
    embedding_revision = Column(String(240), nullable=False)
    embedding = Column(Vector(1024), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

