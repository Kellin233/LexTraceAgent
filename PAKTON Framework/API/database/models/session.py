from sqlalchemy import Column, DateTime, String
from sqlalchemy.sql import func
from ..config import Base


class Session(Base):
    __tablename__ = "sessions"
    session_id = Column(String(128), primary_key=True)
    status = Column(String(32), nullable=False, server_default="active")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

