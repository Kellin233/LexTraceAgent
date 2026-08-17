from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, UniqueConstraint
from sqlalchemy.sql import func
from ..config import Base
import uuid


class ConversationState(Base):
    """Durable, versioned Loop snapshot scoped to one thread and Session."""

    __tablename__ = "conversation_states"

    state_id = Column(String(64), primary_key=True, default=lambda: f"state-{uuid.uuid4().hex}")
    thread_id = Column(String(255), nullable=False, index=True)
    session_id = Column(String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    owner_email = Column(String(255), nullable=True, index=True)
    state_json = Column(JSON, nullable=False, server_default="{}")
    state_version = Column(Integer, nullable=False, server_default="1")
    revision = Column(Integer, nullable=False, server_default="0")
    status = Column(String(32), nullable=False, server_default="active")
    last_job_id = Column(String(128), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("thread_id", "session_id", "owner_email", name="uq_conversation_state_scope"),
    )

