"""
Description:
    Database package for PAKTON API. Contains SQLAlchemy models, repositories,
    and database configuration for conversation tracking.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date  : 2025/11/23
"""

from .config import Base, engine, SessionLocal, get_db, get_db_session, init_db
from .models import (
    User, Conversation, Session, StoredDocument, StoredChunk,
    DocumentProcessingJob, ResearchJob, ConversationState,
)
from .repositories import UserRepository, ConversationRepository, ConversationStateRepository, to_json_safe_state

__all__ = [
    # Configuration
    "Base",
    "engine",
    "SessionLocal",
    "get_db",
    "get_db_session",
    "init_db",
    # Models
    "User",
    "Conversation",
    "Session",
    "StoredDocument",
    "StoredChunk",
    "DocumentProcessingJob",
    "ResearchJob",
    "ConversationState",
    # Repositories
    "UserRepository",
    "ConversationRepository",
    "ConversationStateRepository",
    "to_json_safe_state",
]
