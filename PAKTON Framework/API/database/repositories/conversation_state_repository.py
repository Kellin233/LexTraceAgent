import copy
import json
from typing import Any, Optional

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database.models import ConversationState


STATE_VERSION = 1
MAX_STATE_BYTES = 512_000


def to_json_safe_state(value: Any, *, max_bytes: int = MAX_STATE_BYTES) -> dict:
    """Return a bounded JSON-safe Loop snapshot."""
    def clean(item, depth=0):
        if depth > 8:
            return str(item)
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        if isinstance(item, dict):
            return {str(k): clean(v, depth + 1) for k, v in list(item.items())[:200]}
        if isinstance(item, (list, tuple, set)):
            return [clean(v, depth + 1) for v in list(item)[:500]]
        if hasattr(item, "page_content") and hasattr(item, "metadata"):
            return {"page_content": str(item.page_content or ""), "metadata": clean(dict(item.metadata or {}), depth + 1)}
        if hasattr(item, "model_dump"):
            try:
                return clean(item.model_dump(mode="json"), depth + 1)
            except Exception:
                pass
        return str(item)

    result = clean(copy.deepcopy(value))
    if not isinstance(result, dict):
        result = {"value": result}
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > max_bytes:
        result = {
            "status": result.get("status"),
            "thread_id": result.get("thread_id"),
            "session_id": result.get("session_id"),
            "questions": result.get("questions", [])[-20:],
            "answers": result.get("answers", [])[-20:],
            "messages": result.get("messages", [])[-40:],
            "report": str(result.get("report", ""))[-20_000:],
            "conclusion": str(result.get("conclusion", ""))[-20_000:],
            "responseContext": result.get("responseContext", [])[-100:],
            "state_truncated": True,
        }
    return result


class ConversationStateRepository:
    """Scoped persistence and optimistic updates for Loop snapshots."""

    @staticmethod
    def get(db: Session, thread_id: str, session_id: str, owner_email: Optional[str] = None):
        query = db.query(ConversationState).filter(
            ConversationState.thread_id == thread_id,
            ConversationState.session_id == session_id,
        )
        if owner_email is None:
            query = query.filter(ConversationState.owner_email.is_(None))
        else:
            query = query.filter(ConversationState.owner_email == owner_email)
        return query.first()

    @staticmethod
    def upsert(
        db: Session,
        thread_id: str,
        session_id: str,
        owner_email: Optional[str],
        state: dict,
        status: str = "active",
        last_job_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
    ):
        row = ConversationStateRepository.get(db, thread_id, session_id, owner_email)
        safe_state = to_json_safe_state(state)
        if row is None:
            if expected_revision not in (None, 0):
                raise ValueError("conversation state revision conflict")
            row = ConversationState(
                thread_id=thread_id,
                session_id=session_id,
                owner_email=owner_email,
                state_json=safe_state,
                state_version=STATE_VERSION,
                revision=1,
                status=status,
                last_job_id=last_job_id,
            )
            db.add(row)
        else:
            if expected_revision is not None and row.revision != expected_revision:
                raise ValueError("conversation state revision conflict")
            row.state_json = safe_state
            row.state_version = STATE_VERSION
            row.revision += 1
            row.status = status
            if last_job_id is not None:
                row.last_job_id = last_job_id
        db.commit()
        db.refresh(row)
        return row

    @staticmethod
    def delete(db: Session, thread_id: str, session_id: str, owner_email: Optional[str] = None) -> bool:
        row = ConversationStateRepository.get(db, thread_id, session_id, owner_email)
        if row is None:
            return False
        db.delete(row)
        db.commit()
        return True
