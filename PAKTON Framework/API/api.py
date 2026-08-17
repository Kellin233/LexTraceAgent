"""
Description: 
    FastAPI application providing REST endpoints for the PAKTON multi-agent framework.
    Supports asynchronous operations for EvidenceAgent and ResearchAgent workflows,
    and task status monitoring using Celery for background processing.
    
Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date  : 2025/02/09
"""

from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from celery.result import AsyncResult
from sqlalchemy.orm import Session
from .tasks import celery_app
from .response_template import create_response
from .config import Config
from .auth import get_current_user, SupabaseUser
from .database import (
    get_db, ConversationRepository, Session as SessionModel, StoredDocument,
    DocumentProcessingJob, ResearchJob,
)
from typing import Dict, Any, Optional, List
from collections.abc import Mapping
from .logger import logger
import json
import asyncio
import hashlib
import inspect
import os
import uuid
from pathlib import Path

try:
    # ConversationState is supplied by deployments that enable the loop-state
    # migration.  Keeping this import optional preserves the API's legacy
    # single-pass behavior for older database installations.
    from .database import ConversationStateRepository
except (ImportError, AttributeError):
    ConversationStateRepository = None

app = FastAPI(
    title="Multi Agent Framework Service API",
    description="API for requesting the Multi Agent Framework using FastAPI, Celery, Redis, RabbitMQ.",
    version="1.0.0",
    contact={
        "name": "Petros Raptopoulos",
        "email": "petrosrapto@gmail.com",
    },
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/sessions", tags=["Session Management"])
async def create_session(db: Session = Depends(get_db)):
    session_id = f"session-{uuid.uuid4().hex[:20]}"
    db.add(SessionModel(session_id=session_id))
    db.commit()
    return create_response("Session created", 201, {"session_id": session_id})

class QueryRequest(BaseModel):
    """
    Interact with PAKTON using the Orchestrator agent.
    """
    query: str
    thread_id: Optional[str] = None
    session_id: str
    config: Optional[dict] = None


_ALLOWED_RETRIEVAL_MODES = {"vector", "bm25", "hybrid"}
_ALLOWED_RESPONSE_MODES = {"legal_rag", "contractnli_classification"}


class _QueryConfigError(ValueError):
    def __init__(self, message: str, data: Optional[dict] = None):
        super().__init__(message)
        self.data = data or {}


def _response_mode(agent_config: Optional[dict[str, Any]]) -> str:
    value = (agent_config or {}).get("response_mode", "legal_rag")
    if value not in _ALLOWED_RESPONSE_MODES:
        raise _QueryConfigError(
            "Invalid response_mode",
            {"allowed": sorted(_ALLOWED_RESPONSE_MODES)},
        )
    return value


def _positive_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise _QueryConfigError(f"{field_name} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise _QueryConfigError(f"{field_name} must be a positive integer") from None
    if isinstance(value, float) and value != parsed:
        raise _QueryConfigError(f"{field_name} must be a positive integer")
    if isinstance(value, str) and not value.strip().lstrip("+").isdigit():
        raise _QueryConfigError(f"{field_name} must be a positive integer")
    if parsed <= 0:
        raise _QueryConfigError(f"{field_name} must be a positive integer")
    return parsed


def _query_options(config: Optional[dict]) -> dict:
    options = dict(config or {})
    mode = options.get("mode", "hybrid")
    if mode not in _ALLOWED_RETRIEVAL_MODES:
        raise _QueryConfigError(
            "Invalid retrieval mode",
            {"allowed": sorted(_ALLOWED_RETRIEVAL_MODES)},
        )
    options["mode"] = mode
    if "top_k" in options:
        options["top_k"] = _positive_integer(options["top_k"], "top_k")
    max_num_turns = options.get("max_num_turns", options.get("max_turns", 3))
    if isinstance(max_num_turns, bool):
        raise _QueryConfigError("max_num_turns must be between 1 and 5")
    try:
        max_num_turns = int(max_num_turns)
    except (TypeError, ValueError):
        raise _QueryConfigError("max_num_turns must be between 1 and 5") from None
    if max_num_turns < 1 or max_num_turns > 5:
        raise _QueryConfigError("max_num_turns must be between 1 and 5")
    options["max_num_turns"] = max_num_turns
    return options


def _loop_enabled(config: dict) -> bool:
    value = config.get("loop_enabled", True)
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "off"}
    return bool(value)


def _ready_document_ids(db: Session, session_id: str) -> list[str]:
    return [
        row.document_id
        for row in db.query(StoredDocument.document_id)
        .filter(
            StoredDocument.session_id == session_id,
            StoredDocument.processing_status == "ready",
        )
        .all()
    ]


def _result_status_error(result: Any) -> tuple[str, Optional[str]]:
    """Normalize Orchestrator status/error fields, including streamed items."""
    if not isinstance(result, dict):
        return "error", "Orchestrator returned an invalid result"
    candidates = [result]
    for key in ("result", "chunk"):
        nested = result.get(key)
        if isinstance(nested, dict):
            candidates.append(nested)
            nested_result = nested.get("result")
            if isinstance(nested_result, dict):
                candidates.append(nested_result)
    status = "success"
    error = None
    for candidate in candidates:
        candidate_status = candidate.get("status")
        if candidate_status is not None:
            candidate_status = str(candidate_status).lower()
            if candidate_status != "success":
                status = candidate_status
                error = candidate.get("error") or error
                break
            status = candidate_status
        error = candidate.get("error") or error
    if error and status == "success":
        status = "error"
    if status != "success" and not error:
        error = f"Orchestrator query failed with status: {status}"
    return status, str(error) if error else None


_STATE_PARAMETER_NAMES = {"initial_state", "state", "snapshot", "state_json"}
_STATE_VALUE_KEYS = ("state_json", "state", "snapshot", "initial_state")
_FINAL_RESULT_KEYS = ("result", "response", "chunk")


def _owner_email(user: Optional[SupabaseUser]) -> Optional[str]:
    return user.email if user and user.email else None


def _repository_method(*names: str):
    if ConversationStateRepository is None:
        return None
    for name in names:
        method = getattr(ConversationStateRepository, name, None)
        if callable(method):
            return method
    return None


def _repository_kwargs(method: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    """Filter repository calls without coupling the API to one method spelling."""
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return dict(values)
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return dict(values)
    aliases = {
        "db": values.get("db"),
        "session": values.get("db"),
        "thread_id": values.get("thread_id"),
        "session_id": values.get("session_id"),
        "owner_email": values.get("owner_email"),
        "owner": values.get("owner_email"),
        "user_email": values.get("owner_email"),
        "state": values.get("state"),
        "state_json": values.get("state"),
        "snapshot": values.get("state"),
        "status": values.get("status"),
        "expected_revision": values.get("expected_revision"),
        "revision": values.get("expected_revision"),
    }
    return {
        name: aliases[name]
        for name, parameter in signature.parameters.items()
        if name in aliases
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _state_from_record(record: Any) -> Optional[dict[str, Any]]:
    if record is None:
        return None
    if isinstance(record, Mapping):
        for key in _STATE_VALUE_KEYS:
            state = record.get(key)
            if isinstance(state, Mapping):
                return dict(state)
        # Repositories may return the state document directly.
        if any(key in record for key in ("messages", "questions", "turns", "report", "conclusion")):
            return dict(record)
        return None
    for key in _STATE_VALUE_KEYS:
        state = getattr(record, key, None)
        if isinstance(state, Mapping):
            return dict(state)
    return None


def _record_revision(record: Any) -> Optional[int]:
    value = record.get("revision") if isinstance(record, Mapping) else getattr(record, "revision", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _load_loop_state(
    db: Session,
    *,
    thread_id: Optional[str],
    session_id: str,
    owner_email: Optional[str],
) -> tuple[Optional[dict[str, Any]], Optional[int]]:
    """Load only a state row matching all request scope dimensions."""
    if not thread_id:
        return None, None
    method = _repository_method("get", "get_state", "get_by_scope", "get_by_thread_id")
    if method is None:
        return None, None
    record = method(
        **_repository_kwargs(
            method,
            {
                "db": db,
                "thread_id": thread_id,
                "session_id": session_id,
                "owner_email": owner_email,
            },
        )
    )
    if record is None:
        return None, None

    # Enforce scope again even when an older repository lookup only accepts a
    # thread ID.  Missing scope fields are accepted only when the called method
    # itself accepted the corresponding scope argument.
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    record_session = record.get("session_id") if isinstance(record, Mapping) else getattr(record, "session_id", None)
    record_owner = None
    for key in ("owner_email", "owner", "user_email"):
        value = record.get(key) if isinstance(record, Mapping) else getattr(record, key, None)
        if value is not None:
            record_owner = value
            break
    session_was_scoped = "session_id" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    owner_was_scoped = any(name in parameters for name in ("owner_email", "owner", "user_email")) or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if record_session is not None and str(record_session) != session_id:
        return None, None
    if record_session is None and not session_was_scoped:
        return None, None
    if record_owner != owner_email:
        if record_owner is not None or not owner_was_scoped:
            return None, None
    return _state_from_record(record), _record_revision(record)


def _save_loop_state(
    db: Session,
    *,
    thread_id: Optional[str],
    session_id: str,
    owner_email: Optional[str],
    state: Any,
    status: str,
    expected_revision: Optional[int],
) -> Optional[int]:
    if not thread_id or not isinstance(state, Mapping):
        return expected_revision
    method = _repository_method("upsert", "save", "save_state", "upsert_state")
    if method is None:
        return expected_revision
    record = method(
        **_repository_kwargs(
            method,
            {
                "db": db,
                "thread_id": thread_id,
                "session_id": session_id,
                "owner_email": owner_email,
                "state": dict(state),
                "status": status,
                "expected_revision": expected_revision,
            },
        )
    )
    revision = _record_revision(record)
    return revision if revision is not None else expected_revision


def _event_value(result: Mapping[str, Any], key: str) -> Any:
    event = result.get("event")
    if isinstance(event, Mapping) and event.get(key) is not None:
        return event[key]
    if result.get(key) is not None:
        return result[key]
    chunk = result.get("chunk")
    if isinstance(chunk, Mapping) and chunk.get(key) is not None:
        return chunk[key]
    return None


def _state_snapshot(result: Any) -> Optional[dict[str, Any]]:
    if not isinstance(result, Mapping):
        return None
    candidates = [result, result.get("event"), result.get("chunk"), result.get("result")]
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        for key in ("state_snapshot", "snapshot", "state"):
            snapshot = candidate.get(key)
            if isinstance(snapshot, Mapping):
                return dict(snapshot)
    return None


def _final_result(result: Any) -> dict[str, Any]:
    """Find the authoritative Loop result within an Orchestrator envelope."""
    if not isinstance(result, Mapping):
        return {}
    candidates = [result]
    for key in _FINAL_RESULT_KEYS:
        nested = result.get(key)
        if isinstance(nested, Mapping):
            candidates.append(nested)
            nested_result = nested.get("result")
            if isinstance(nested_result, Mapping):
                candidates.append(nested_result)
    score_keys = {"conclusion", "report", "messages", "turns", "responseContext", "stop_reason"}
    return dict(max(candidates, key=lambda candidate: len(score_keys.intersection(candidate))))


def _final_answer(result: Any) -> str:
    """Prefer the Loop's conclusion/response over its last historical turn."""
    final = _final_result(result)
    conclusion = final.get("conclusion")
    if conclusion not in (None, ""):
        return str(conclusion)
    response = final.get("response")
    if isinstance(response, Mapping):
        for key in ("conclusion", "content", "answer", "output", "text"):
            if response.get(key) not in (None, ""):
                return str(response[key])
        messages = response.get("messages")
        if isinstance(messages, list) and messages:
            message = messages[-1]
            if isinstance(message, Mapping):
                return str(message.get("content", ""))
            return str(getattr(message, "content", message))
    if response not in (None, ""):
        return str(response)
    for key in ("answer", "output", "report", "content"):
        if final.get(key) not in (None, ""):
            return str(final[key])
    messages = final.get("messages")
    if isinstance(messages, list) and messages:
        message = messages[-1]
        if isinstance(message, Mapping):
            return str(message.get("content", ""))
        return str(getattr(message, "content", message))
    return ""


def _step_payload(result: Mapping[str, Any]) -> tuple[str, str, list[Any], Any]:
    event = result.get("event")
    event = event if isinstance(event, Mapping) else result
    payload = event.get("payload")
    payload = payload if isinstance(payload, Mapping) else {}
    content = payload.get("content")
    if content is None:
        for key in ("answer", "question", "report", "conclusion", "response", "message"):
            if payload.get(key) is not None:
                content = payload[key]
                break
    if content is None:
        content = _final_answer(event)
    message_type = str(payload.get("message_type") or event.get("message_type") or "assistant")
    tool_calls = payload.get("tool_calls", event.get("tool_calls", []))
    artifact = payload.get("artifact", event.get("artifact", ""))
    return str(content or ""), message_type, list(tool_calls or []), artifact


def _invoke_with_initial_state(method: Any, *args: Any, initial_state: Optional[dict[str, Any]]) -> Any:
    if initial_state is None:
        return method(*args)
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return method(*args, initial_state=initial_state)
    parameters = signature.parameters
    if "initial_state" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        return method(*args, initial_state=initial_state)
    # Transitional Orchestrator versions carry the state through config.
    options = dict(args[-1])
    options["initial_state"] = initial_state
    return method(*args[:-1], options)


async def _await_if_needed(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


@app.post("/query/celery", tags=["Orchestrator Operations"])
async def process_query_celery(
    request: QueryRequest,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Process a query using the Orchestrator agent**

    This endpoint processes a query using the Orchestrator agent with optional thread ID for conversation continuity.
    Requires authentication.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Request Parameters:**
    - `query`: The user query to process
    - `thread_id`: Optional thread ID for conversation continuity
    - `config`: Optional configuration dictionary for model settings
        - `model`: The model's configuration to use
            - `API`: Optional string specifying the model's API
            - `model_id`: Optional string specifying the model ID

    **Response:**
    - Returns a **task_id** that can be used to track the query processing operation.

    **Example Request:**
    ```json
    {
        "query": "What is the weather like today?",
        "thread_id": "thread_123",
        "config": {
            "model": {
                "API": "openai",
                "model_id": "gpt-4o"
            }
        }
    }
    ```
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    try:
        options = _query_options(request.config)
    except _QueryConfigError as exc:
        return create_response(str(exc), 400, exc.data)
    if db.get(SessionModel, request.session_id) is None:
        return create_response("A valid session_id is required", 400, {})
    logger.info(f"Processing Celery query request - User: {user_info}, Query length: {len(request.query)}, Thread ID: {request.thread_id}")

    try:
        user_email = user.email if user and user.email else None
        if not _loop_enabled(options):
            ready_document_ids = _ready_document_ids(db, request.session_id)
            if not ready_document_ids:
                return create_response("Session has no ready documents", 400, {})
            # Explicit opt-out retains the historical single-pass task and its
            # original message shape for existing integrations.
            task = celery_app.send_task(
                f'{Config.SERVICE_NAME}.tasks.process_query',
                args=[request.query, request.thread_id, options, user_email, request.session_id],
                queue=Config.RESEARCH_QUEUE,
            )
            logger.info(f"Legacy Celery task created successfully - Task ID: {task.id}")
            return create_response("Query processing started", 202, {"task_id": task.id})

        ready_document_ids = _ready_document_ids(db, request.session_id)
        if not ready_document_ids:
            return create_response("Session has no ready documents", 400, {})
        initial_state, state_revision = _load_loop_state(
            db,
            thread_id=request.thread_id,
            session_id=request.session_id,
            owner_email=_owner_email(user),
        )
        if initial_state:
            options["initial_state"] = initial_state
        job_id = f"research-{uuid.uuid4().hex[:20]}"
        agent_config = dict(options)
        agent_config["_research_agent"] = {
            "thread_id": request.thread_id,
            "max_num_turns": options["max_num_turns"],
            "initial_state": initial_state,
            "state_revision": state_revision,
            "owner_email": _owner_email(user),
        }
        job = ResearchJob(
            job_id=job_id,
            session_id=request.session_id,
            question=request.query,
            instructions=str(options.get("instructions", "") or ""),
            agent_config=agent_config,
            search_config=dict(options),
            retrieval_mode=options["mode"],
            context_mode="interrogation",
            scope_document_ids=ready_document_ids,
        )
        db.add(job)
        db.commit()
        task = celery_app.send_task(
            f"{Config.SERVICE_NAME}.tasks.research",
            args=[job_id],
            queue=Config.RESEARCH_QUEUE,
        )
        job.celery_task_id = task.id
        db.commit()
        logger.info(f"ResearchAgent Celery task created successfully - Task ID: {task.id}")
        return create_response("Query processing started", 202, {"task_id": task.id, "job_id": job_id})
    except Exception as e:
        logger.error(f"Failed to create Celery task: {str(e)}")
        return create_response("Failed to start query processing", 500, {"error": str(e)})

@app.post("/query/sse", tags=["Orchestrator Operations"])
async def process_query_sse(
    request: QueryRequest,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Process a query using the Orchestrator with Server-Sent Events (SSE)**

    This endpoint processes a query using the Orchestrator and streams the response in real-time
    using Server-Sent Events (SSE). Requires authentication.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Request Parameters:**
    - `query`: The user query to process
    - `thread_id`: Optional thread ID for conversation continuity
    - `config`: Optional configuration dictionary for model settings
        - `model`: The model's configuration to use
            - `API`: Optional string specifying the model's API
            - `model_id`: Optional string specifying the model ID

    **Response:**
    - Returns a streaming response with real-time updates
    - Events are sent as JSON data with the following structure:
      - `type`: "chunk" for partial data, "complete" for completion, "error" for errors
      - `thread_id`: The thread ID used for the conversation
      - `chunk`: The partial response data (only for "chunk" type)
      - `error`: Error message (only for "error" type)

    **Example Request:**
    ```json
    {
        "query": "What is the weather like today?",
        "thread_id": "thread_123",
        "config": {
            "model": {
                "API": "openai",
                "model_id": "gpt-4o"
            }
        }
    }
    ```

    **Example SSE Response:**
    ```
    data: {"type": "chunk", "thread_id": "thread_123", "chunk": {...}}

    data: {"type": "chunk", "thread_id": "thread_123", "chunk": {...}}

    data: {"type": "complete"}
    ```
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    try:
        options = _query_options(request.config)
    except _QueryConfigError as exc:
        return create_response(str(exc), 400, exc.data)
    if db.get(SessionModel, request.session_id) is None:
        return create_response("A valid session_id is required", 400, {})
    ready_document_ids = _ready_document_ids(db, request.session_id)
    if not ready_document_ids:
        return create_response("Session has no ready documents", 400, {})
    options.update(
        {
            "session_id": request.session_id,
            "scope_document_ids": ready_document_ids,
            "loop_enabled": _loop_enabled(options),
        }
    )
    initial_state, state_revision = _load_loop_state(
        db,
        thread_id=request.thread_id,
        session_id=request.session_id,
        owner_email=_owner_email(user),
    )
    if initial_state:
        options["initial_state"] = initial_state

    async def event_stream():
        try:
            logger.debug("Starting SSE event stream")
            # Import here to avoid circular imports
            from Orchestrator import Orchestrator
            
            async with Orchestrator() as orchestrator:
                logger.debug("Orchestrator initialized successfully")
                result = await orchestrator.process_query(
                    request.query,
                    request.thread_id,
                    options,
                )
                status, error = _result_status_error(result)
                if status != "success":
                    thread_id = result.get("thread_id") if isinstance(result, dict) else None
                    yield f"data: {json.dumps({'type': 'error', 'thread_id': thread_id or request.thread_id, 'error': error})}\n\n"
                    return
                
                logger.info(f"Query processed successfully - Result: {result}")
                final_state = _final_result(result)
                thread_id = result.get("thread_id") or request.thread_id
                if final_state and thread_id:
                    state_revision = _save_loop_state(
                        db,
                        thread_id=thread_id,
                        session_id=request.session_id,
                        owner_email=_owner_email(user),
                        state=final_state,
                        status="completed",
                        expected_revision=state_revision,
                    )
                
                # Track conversation in database if user is authenticated
                if user and user.email:
                    try:
                        thread_id = result["thread_id"]
                        
                        # Get or create conversation
                        conversation = ConversationRepository.get_by_thread_id(db, thread_id)
                        if not conversation:
                            # Use the first 500 characters of the query as the title
                            title = request.query[:500] if len(request.query) <= 500 else request.query[:497] + "..."
                            ConversationRepository.create(
                                db=db,
                                thread_id=thread_id,
                                user_email=user.email,
                                title=title
                            )
                        
                        # Update message count and timestamp (count only human and AI messages)
                        messages = result['response']['messages']
                        message_count = ConversationRepository.count_human_and_ai_messages(messages)
                        ConversationRepository.update_message_count_and_timestamp(
                            db=db,
                            thread_id=thread_id,
                            message_count=message_count
                        )
                        
                        logger.info(f"Conversation tracked for user {user.email}, thread {thread_id}")
                    except Exception as db_error:
                        logger.error(f"Failed to track conversation: {str(db_error)}")
                        # Continue despite database error
                
                # Format as SSE using the synthesized Loop conclusion when available.
                data = {
                    "type": "chunk",
                    "thread_id": result["thread_id"],
                    "chunk": _final_answer(result),
                }
                yield f"data: {json.dumps(data)}\n\n"
                
                # Send completion event
                yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                logger.debug("SSE stream completed successfully")
                
        except Exception as e:
            logger.error(f"Error processing SSE query: {str(e)}", exc_info=True)
            error_data = {
                "type": "error",
                "error": str(e)
            }
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return StreamingResponse(
        event_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
        }
    )

@app.post("/query/stream_steps/sse", tags=["Orchestrator Operations"])
async def process_query_stream_steps_sse(
    request: QueryRequest,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Process a query using Orchestrator with streaming intermediate steps via Server-Sent Events (SSE)**

    This endpoint processes a query using the Orchestrator and streams intermediate steps in real-time
    using Server-Sent Events (SSE). Unlike the regular SSE endpoint, this one shows the agent's
    thinking process and intermediate steps. Requires authentication.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Request Parameters:**
    - `query`: The user query to process
    - `thread_id`: Optional thread ID for conversation continuity
    - `config`: Optional configuration dictionary for model settings
        - `model`: The model's configuration to use
            - `API`: Optional string specifying the model's API
            - `model_id`: Optional string specifying the model ID

    **Response:**
    - Returns a streaming response with real-time updates of intermediate steps
    - Events are sent as JSON data with the following structure:
      - `type`: "step" for intermediate steps, "error" for errors
      - `thread_id`: The thread ID used for the conversation
      - `step`: The intermediate step data (only for "step" type)
      - `error`: Error message (only for "error" type)

    **Example Request:**
    ```json
    {
        "query": "What is the weather like today?",
        "thread_id": "thread_123",
        "config": {
            "model": {
                "API": "openai",
                "model_id": "gpt-4o"
            }
        }
    ```

    **Example SSE Response:**
    ```
    data: {"type": "step", "thread_id": "thread_123", "step": {...}}

    data: {"type": "step", "thread_id": "thread_123", "step": {...}}

    data: {"type": "complete"}
    ```
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    try:
        options = _query_options(request.config)
    except _QueryConfigError as exc:
        return create_response(str(exc), 400, exc.data)
    if db.get(SessionModel, request.session_id) is None:
        return create_response("A valid session_id is required", 400, {})
    ready_document_ids = _ready_document_ids(db, request.session_id)
    if not ready_document_ids:
        return create_response("Session has no ready documents", 400, {})
    options.update(
        {
            "session_id": request.session_id,
            "scope_document_ids": ready_document_ids,
            "loop_enabled": _loop_enabled(options),
        }
    )
    initial_state, state_revision = _load_loop_state(
        db,
        thread_id=request.thread_id,
        session_id=request.session_id,
        owner_email=_owner_email(user),
    )
    if initial_state:
        options["initial_state"] = initial_state
    
    async def event_stream():
        try:
            logger.debug("Starting streaming steps SSE event stream")
            # Import here to avoid circular imports
            from Orchestrator import Orchestrator
            
            async with Orchestrator() as orchestrator:
                logger.debug("Orchestrator initialized successfully for streaming steps")
                
                response_thread_id = None
                all_chunks = []  # Store all chunks to count messages later
                
                async for result in orchestrator.process_query_stream(
                    request.query,
                    request.thread_id,
                    options,
                ):
                    status, error = _result_status_error(result)
                    if status != "success":
                        thread_id = result.get("thread_id") if isinstance(result, dict) else None
                        yield f"data: {json.dumps({'type': 'error', 'thread_id': thread_id or request.thread_id, 'error': error})}\n\n"
                        return
                    response_thread_id = result["thread_id"]
                    chunk = result["chunk"]
                    snapshot = _state_snapshot(result)
                    if snapshot is not None and response_thread_id:
                        state_revision = _save_loop_state(
                            db,
                            thread_id=response_thread_id,
                            session_id=request.session_id,
                            owner_email=_owner_email(user),
                            state=snapshot,
                            status="active",
                            expected_revision=state_revision,
                        )
                    phase = _event_value(result, "phase")
                    turn = _event_value(result, "turn")
                    event_id = _event_value(result, "event_id")
                    payload = result.get("payload") if isinstance(result, Mapping) else None

                    if isinstance(payload, Mapping):
                        event_content = payload.get("content")
                        if event_content is None:
                            for key in ("question", "answer", "report", "conclusion", "response", "message"):
                                if payload.get(key) is not None:
                                    event_content = payload[key]
                                    break
                        event_tools = payload.get("tool_calls") or []
                        step_data = {
                            "type": "step",
                            "thread_id": response_thread_id,
                            "phase": phase,
                            "turn": turn,
                            "event_id": event_id,
                            "step": {
                                "content": str(event_content or ""),
                                "message_type": str(payload.get("message_type") or "assistant"),
                                "timestamp": asyncio.get_event_loop().time(),
                                "tool_calls": event_tools,
                                "artifact": payload.get("artifact", ""),
                                "event_id": event_id,
                            },
                        }
                        yield f"data: {json.dumps(step_data)}\n\n"
                        continue
                    messages = chunk.get("messages", []) if isinstance(chunk, dict) else []
                    if isinstance(chunk, str):
                        messages = [{"role": "assistant", "content": chunk}]
                    if messages:
                        last_message = messages[-1]
                        # if hasattr(last_message, 'content') and last_message.content:
                        # Extract tool calls information if present
                        tool_calls = []
                        if isinstance(last_message, dict) and last_message.get('tool_calls'):
                            for tool_call in last_message['tool_calls']:
                                tool_call_info = {
                                    "name": tool_call.get('name', ''),
                                    "arguments": tool_call.get('args', {})
                                }
                                tool_calls.append(tool_call_info)
                        

                        # Send intermediate step
                        step_data = {
                            "type": "step",
                            "thread_id": response_thread_id,
                            "phase": phase,
                            "turn": turn,
                            "event_id": event_id,
                            "step": {
                                "content": last_message.get('content', '') if isinstance(last_message, dict) else "",
                                "message_type": last_message.get('role', 'unknown') if isinstance(last_message, dict) else "unknown",
                                "timestamp": asyncio.get_event_loop().time(),
                                "tool_calls": tool_calls,
                                "artifact": last_message.get('artifact', '') if isinstance(last_message, dict) else "",
                                "event_id": event_id,
                            }
                        }
                        yield f"data: {json.dumps(step_data)}\n\n"
                
                # Track conversation in database after streaming completes
                if user and user.email and response_thread_id:
                    try:
                        # Get or create conversation
                        conversation = ConversationRepository.get_by_thread_id(db, response_thread_id)
                        if not conversation:
                            # Use the first 500 characters of the query as the title
                            title = request.query[:500] if len(request.query) <= 500 else request.query[:497] + "..."
                            ConversationRepository.create(
                                db=db,
                                thread_id=response_thread_id,
                                user_email=user.email,
                                title=title
                            )
                        
                        # Update message count and timestamp (count only human and AI messages)
                        # Extract all messages from collected chunks
                        all_messages = []
                        for chunk in all_chunks:
                            if isinstance(chunk, dict) and chunk.get("messages"):
                                all_messages.extend(chunk["messages"])
                            elif isinstance(chunk, str):
                                all_messages.append({"role": "assistant", "content": chunk})
                        
                        # Count only human and AI messages
                        message_count = ConversationRepository.count_human_and_ai_messages(all_messages)
                        ConversationRepository.update_message_count_and_timestamp(
                            db=db,
                            thread_id=response_thread_id,
                            message_count=message_count
                        )
                        
                        logger.info(f"Conversation tracked for user {user.email}, thread {response_thread_id}")
                    except Exception as db_error:
                        logger.error(f"Failed to track conversation: {str(db_error)}")
                        # Continue despite database error
            
                # Send completion event
                yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                logger.debug("Streaming steps SSE stream completed successfully")
                
        except Exception as e:
            logger.error(f"Error processing streaming steps SSE query: {str(e)}", exc_info=True)
            error_data = {
                "type": "error",
                "error": str(e)
            }
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return StreamingResponse(
        event_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
        }
    )

@app.post("/index/document/", tags=["Orchestrator Operations"])
async def index_document(
    metadata: str = Form(...),
    file: UploadFile = File(...),
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    **Index a document with metadata**

    This endpoint accepts a file and its associated metadata for indexing.
    Requires authentication.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Request Format:** `multipart/form-data`
    
    **Parameters:**
    - `metadata` (Form field): JSON string containing document metadata
    - `file` (File): The document to be indexed

    **Request Body Example:**
    ```json
    {
        "metadata": {
            "title": "Sample Document",
            "author": "John Doe",
            "date": "2025-02-15",
            "tags": ["report", "technical"]
        },
        "file": <binary_file_content>
    }
    ```

    **Response:**
    - Returns a **task_id** that can be used to track the indexing operation.
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    logger.info(f"Indexing document - User: {user_info}, File: {file.filename}")
    
    try:
        # Parse the metadata string into a dictionary
        metadata_dict = json.loads(metadata)
        
        session_id = metadata_dict.get("session_id")
        if not session_id or db.get(SessionModel, session_id) is None:
            return create_response("A valid session_id is required", 400, {})
        filename = Path(file.filename or "document").name
        file_content = await file.read()
        if not file_content:
            return create_response("File is empty", 400, {})
        digest = hashlib.sha256(file_content).hexdigest()
        existing = db.query(StoredDocument).filter(
            StoredDocument.session_id == session_id,
            StoredDocument.file_sha256 == digest,
        ).first()
        if existing:
            return create_response("Document already exists", 200, {"document_id": existing.document_id})
        document_id = f"document-{uuid.uuid4().hex[:20]}"
        root = Path(os.getenv("DOCUMENT_ROOT", "/data/documents")).resolve()
        directory = root / document_id
        directory.mkdir(parents=True, exist_ok=True)
        storage_path = directory / filename
        storage_path.write_bytes(file_content)
        document = StoredDocument(
            document_id=document_id,
            session_id=session_id,
            title=str(metadata_dict.get("title") or Path(filename).stem),
            file_name=filename,
            media_type=file.content_type or "application/octet-stream",
            extension=Path(filename).suffix.lower().lstrip("."),
            size_bytes=len(file_content),
            file_sha256=digest,
            storage_key=str(storage_path),
        )
        processing_job_id = f"docjob-{uuid.uuid4().hex[:20]}"
        db.add(document)
        db.add(DocumentProcessingJob(job_id=processing_job_id, document_id=document_id))
        db.commit()
        task = celery_app.send_task(
            f'{Config.SERVICE_NAME}.tasks.index_document',
            args=[document_id, processing_job_id],
            queue=Config.DOCUMENT_QUEUE
        )
        return create_response("Indexing operation started", 202, {"task_id": task.id, "document_id": document_id, "processing_job_id": processing_job_id})
    
    except json.JSONDecodeError:
        return create_response("Invalid metadata format", 400, {"error": "Metadata must be a valid JSON string"})
    except Exception as e:
        return create_response("Error processing request", 500, {"error": str(e)})

class EvidenceRequest(BaseModel):
    """
    Request PAKTON for evidence retrieval using the EvidenceAgent.
    """
    query: str
    session_id: str
    instructions: str = ""
    agent_config: Optional[Dict[str, Any]] = None
    search_config: Optional[Dict[str, Any]] = None


class DirectEvidenceRequest(BaseModel):
    """Run the answer generator against the session's full parsed documents."""
    model_config = ConfigDict(extra="forbid")

    query: str
    session_id: str
    instructions: str = ""
    return_chunks: bool = False
    max_chars: Optional[int] = None
    response_mode: str = "legal_rag"

@app.post("/evidence/", tags=["EvidenceAgent Operations"])
async def evidence(
    request: EvidenceRequest,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    **Execute an EvidenceAgent operation**

    This endpoint processes a research query using the EvidenceAgent agent.
    Requires authentication.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Request Parameters:**
    - `query`: The search query to research
    - `instructions`: Optional instructions for the EvidenceAgent
    - `agent_config`: Optional configuration for the EvidenceAgent agent initialization
    - `search_config`: Optional configuration for the search operation

    **Response:**
    - Returns a **task_id** that can be used to track the research operation.
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    logger.info(f"Evidence request - User: {user_info}, Query: {request.query}")
    options = request.search_config or {}
    mode = options.get("mode", "hybrid")
    if mode not in {"vector", "bm25", "hybrid"}:
        return create_response("Invalid retrieval mode", 400, {"allowed": ["vector", "bm25", "hybrid"]})
    if db.get(SessionModel, request.session_id) is None:
        return create_response("A valid session_id is required", 400, {})
    try:
        response_mode = _response_mode(request.agent_config)
    except _QueryConfigError as exc:
        return create_response(str(exc), 400, exc.data)
    invalid_keys = set(options) - {"mode", "top_k", "return_chunks"}
    if invalid_keys:
        return create_response(
            "search_config only supports mode, top_k and return_chunks",
            400,
            {"invalid": sorted(invalid_keys)},
        )
    if "top_k" in options:
        try:
            if int(options["top_k"]) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            return create_response("top_k must be a positive integer", 400, {})
    ready_document_ids = _ready_document_ids(db, request.session_id)
    if not ready_document_ids:
        return create_response("Session has no ready documents", 400, {})
    job_id = f"research-{uuid.uuid4().hex[:20]}"
    job = ResearchJob(
        job_id=job_id,
        session_id=request.session_id,
        question=request.query,
        instructions=request.instructions or "",
        agent_config={**(request.agent_config or {}), "response_mode": response_mode},
        search_config={**options, "mode": mode},
        retrieval_mode=mode,
        scope_document_ids=ready_document_ids,
    )
    db.add(job)
    db.commit()
    task = celery_app.send_task(
        f'{Config.SERVICE_NAME}.tasks.evidence',
        args=[job_id],
        queue=Config.RESEARCH_QUEUE
    )
    job.celery_task_id = task.id
    db.commit()
    return create_response("Evidence operation started", 202, {"task_id": task.id, "job_id": job_id})


@app.post("/evidence/direct/", tags=["EvidenceAgent Operations"])
async def evidence_direct(
    request: DirectEvidenceRequest,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Run an ablation job with the full parsed document as context."""
    if db.get(SessionModel, request.session_id) is None:
        return create_response("A valid session_id is required", 400, {})
    if request.max_chars is not None and request.max_chars <= 0:
        return create_response("max_chars must be a positive integer", 400, {})
    if request.response_mode not in _ALLOWED_RESPONSE_MODES:
        return create_response(
            "Invalid response_mode",
            400,
            {"allowed": sorted(_ALLOWED_RESPONSE_MODES)},
        )
    ready_document_ids = [
        row.document_id
        for row in db.query(StoredDocument.document_id)
        .filter(
            StoredDocument.session_id == request.session_id,
            StoredDocument.processing_status == "ready",
        )
        .all()
    ]
    if not ready_document_ids:
        return create_response("Session has no ready documents", 400, {})
    job_id = f"research-{uuid.uuid4().hex[:20]}"
    job = ResearchJob(
        job_id=job_id,
        session_id=request.session_id,
        question=request.query,
        instructions=request.instructions or "",
        agent_config={
            "return_chunks": bool(request.return_chunks),
            "response_mode": request.response_mode,
        },
        search_config={},
        retrieval_mode="",
        context_mode="full_document",
        context_limit_chars=int(request.max_chars or Config.DIRECT_CONTEXT_MAX_CHARS),
        scope_document_ids=ready_document_ids,
    )
    db.add(job)
    db.commit()
    task = celery_app.send_task(
        f"{Config.SERVICE_NAME}.tasks.evidence",
        args=[job_id],
        queue=Config.RESEARCH_QUEUE,
    )
    job.celery_task_id = task.id
    db.commit()
    return create_response("Direct evidence operation started", 202, {"task_id": task.id, "job_id": job_id})

class ResearchRequest(BaseModel):
    """
    Request PAKTON for a document-scoped, multi-turn ResearchAgent workflow.

    The historical camelCase fields are intentionally retained because they are
    part of the public API contract.
    """
    userQuery: str
    userContext: str = ""
    userInstructions: str = ""
    session_id: str
    thread_id: Optional[str] = None
    max_num_turns: int = 3
    search_config: Optional[Dict[str, Any]] = None
    agent_config: Optional[Dict[str, Any]] = None


@app.post("/research/", tags=["ResearchAgent Operations"])
async def research(
    request: ResearchRequest,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    **Execute a document-scoped ResearchAgent operation**

    The request is converted to a frozen ResearchJob before it is dispatched.
    The Celery message therefore contains only the job ID; all user-provided
    configuration and the document scope are loaded from the database by the
    worker.
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    logger.info(f"ResearchAgent request - User: {user_info}, Query: {request.userQuery}")

    options = dict(request.search_config or {})
    mode = options.get("mode", "hybrid")
    if mode not in {"vector", "bm25", "hybrid"}:
        return create_response("Invalid retrieval mode", 400, {"allowed": ["vector", "bm25", "hybrid"]})
    invalid_keys = set(options) - {"mode", "top_k", "return_chunks"}
    if invalid_keys:
        return create_response(
            "search_config only supports mode, top_k and return_chunks",
            400,
            {"invalid": sorted(invalid_keys)},
        )
    if "top_k" in options:
        try:
            if int(options["top_k"]) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            return create_response("top_k must be a positive integer", 400, {})
    if request.max_num_turns < 1 or request.max_num_turns > 5:
        return create_response("max_num_turns must be between 1 and 5", 400, {})
    if db.get(SessionModel, request.session_id) is None:
        return create_response("A valid session_id is required", 400, {})

    ready_document_ids = _ready_document_ids(db, request.session_id)
    if not ready_document_ids:
        return create_response("Session has no ready documents", 400, {})

    initial_state, state_revision = _load_loop_state(
        db,
        thread_id=request.thread_id,
        session_id=request.session_id,
        owner_email=_owner_email(user),
    )
    # ResearchJob predates ResearchAgent-specific columns.  Keep the
    # additional request values in a reserved JSON object rather than adding a
    # migration, while leaving the caller's agent configuration unchanged.
    agent_config = dict(request.agent_config or {})
    agent_config["_research_agent"] = {
        "user_context": request.userContext or "",
        "thread_id": request.thread_id,
        "max_num_turns": request.max_num_turns,
        "initial_state": initial_state,
        "state_revision": state_revision,
        "owner_email": _owner_email(user),
    }
    search_config = {**options, "mode": mode}
    job_id = f"research-{uuid.uuid4().hex[:20]}"
    job = ResearchJob(
        job_id=job_id,
        session_id=request.session_id,
        question=request.userQuery,
        instructions=request.userInstructions or "",
        agent_config=agent_config,
        search_config=search_config,
        retrieval_mode=mode,
        context_mode="interrogation",
        scope_document_ids=ready_document_ids,
    )
    db.add(job)
    db.commit()
    task = celery_app.send_task(
        f"{Config.SERVICE_NAME}.tasks.research",
        args=[job_id],
        queue=Config.RESEARCH_QUEUE,
    )
    job.celery_task_id = task.id
    db.commit()
    return create_response("Research operation started", 202, {"task_id": task.id, "job_id": job_id})

@app.get("/task_status/{task_id}", tags=["Task Management"])
async def get_task_status(
    task_id: str,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    **Check the status of an asynchronous task**

    Requires authentication to prevent unauthorized access to task results.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Example Call:**
    ```
    GET /task_status/06c21d13-ed66-44f9-a55e-43020e538bbd
    ```

    **Possible Task Statuses:**
    - `"PENDING"` → Task received but not started.
    - `"STARTED"` → Task is currently executing.
    - `"SUCCESS"` → Task completed successfully.
    - `"FAILURE"` → Task failed.
    - `"RETRY"` → Task is being retried.
    - `"REVOKED"` → Task was canceled before completion.

    **Response Example:**
    ```json
    {
        "task_id": "06c21d13-ed66-44f9-a55e-43020e538bbd",
        "task_status": "SUCCESS",
        "task_response": { "message": "File deleted successfully" }
    }
    ```
    """
    user_info = f"{user.email} ({user.user_id})" if user else "anonymous (auth disabled)"
    logger.info(f"Task status check - User: {user_info}, Task ID: {task_id}")

    task_result = AsyncResult(task_id, app=celery_app)
    research_job = db.query(ResearchJob).filter(ResearchJob.celery_task_id == task_id).first()
    return create_response(
        "Task status retrieved", 200,
        {
            "task_id": task_id,
            "task_status": task_result.status,  
            "task_response": task_result.result if task_result.ready() else None,
            "research_job": (
                {
                    "job_id": research_job.job_id,
                    "status": research_job.status,
                    "result": research_job.result_json if research_job.result_json else None,
                    "error": research_job.error_message or None,
                }
                if research_job is not None else None
            ),
        }
    )

@app.get("/conversations", tags=["Conversation Management"])
async def get_user_conversations(
    limit: Optional[int] = 50,
    offset: int = 0,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Get all conversations for the authenticated user**

    Retrieves a list of conversations associated with the authenticated user,
    ordered by most recently updated first.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Query Parameters:**
    - `limit`: Maximum number of conversations to return (default: 50)
    - `offset`: Number of conversations to skip for pagination (default: 0)

    **Response Example:**
    ```json
    {
        "message": "Conversations retrieved successfully",
        "statusCode": 200,
        "data": {
            "conversations": [
                {
                    "thread_id": "thread_123",
                    "user_email": "user@example.com",
                    "title": "Weather Discussion",
                    "last_message": "The weather is sunny today...",
                    "created_at": "2025-11-23T10:00:00",
                    "updated_at": "2025-11-23T12:30:00"
                }
            ],
            "total": 10,
            "limit": 50,
            "offset": 0
        }
    }
    ```
    """
    if not user or not user.email:
        return create_response("Authentication required", 401, {})
    
    user_info = f"{user.email} ({user.user_id})"
    logger.info(f"Fetching conversations for user: {user_info}")
    
    try:
        conversations = ConversationRepository.get_by_user_email(
            db, user.email, limit=limit, offset=offset
        )
        total = ConversationRepository.count_by_user(db, user.email)
        
        return create_response(
            "Conversations retrieved successfully",
            200,
            {
                "conversations": [conv.to_dict() for conv in conversations],
                "total": total,
                "limit": limit,
                "offset": offset
            }
        )
    except Exception as e:
        logger.error(f"Error retrieving conversations: {str(e)}")
        return create_response("Failed to retrieve conversations", 500, {"error": str(e)})

@app.get("/conversations/{thread_id}", tags=["Conversation Management"])
async def get_conversation(
    thread_id: str,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Get a specific conversation by thread ID**

    Retrieves details of a specific conversation. Users can only access their own conversations.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Response Example:**
    ```json
    {
        "message": "Conversation retrieved successfully",
        "statusCode": 200,
        "data": {
            "thread_id": "thread_123",
            "user_email": "user@example.com",
            "title": "Weather Discussion",
            "last_message": "The weather is sunny today...",
            "created_at": "2025-11-23T10:00:00",
            "updated_at": "2025-11-23T12:30:00"
        }
    }
    ```
    """
    if not user or not user.email:
        return create_response("Authentication required", 401, {})
    
    logger.info(f"Fetching conversation {thread_id} for user {user.email}")
    
    try:
        conversation = ConversationRepository.get_by_thread_id(db, thread_id)
        
        if not conversation:
            return create_response("Conversation not found", 404, {})
        
        # Verify the conversation belongs to the user
        if conversation.user_email != user.email:
            return create_response("Access denied", 403, {})
        
        return create_response(
            "Conversation retrieved successfully",
            200,
            conversation.to_dict()
        )
    except Exception as e:
        logger.error(f"Error retrieving conversation: {str(e)}")
        return create_response("Failed to retrieve conversation", 500, {"error": str(e)})

@app.get("/conversations/{thread_id}/messages", tags=["Conversation Management"])
async def get_conversation_messages(
    thread_id: str,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Get conversation messages by thread ID**

    Retrieves the full message history of a specific conversation thread.
    Users can only access their own conversations.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Response Example:**
    ```json
    {
        "message": "Conversation messages retrieved successfully",
        "statusCode": 200,
        "data": {
            "thread_id": "thread_123",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the weather like?"
                },
                {
                    "role": "assistant",
                    "content": "The weather is sunny today.",
                    "timelineItems": [...]
                }
            ]
        }
    }
    ```
    """
    if not user or not user.email:
        return create_response("Authentication required", 401, {})
    
    logger.info(f"Fetching conversation messages for thread {thread_id}, user {user.email}")
    
    try:
        # First verify the conversation exists and belongs to the user
        conversation = ConversationRepository.get_by_thread_id(db, thread_id)
        
        if not conversation:
            return create_response("Conversation not found", 404, {})
        
        # Verify the conversation belongs to the user
        if conversation.user_email != user.email:
            return create_response("Access denied", 403, {})
        
        # Get conversation messages from the plain Orchestrator store.
        from Orchestrator import Orchestrator
        
        async with Orchestrator() as orchestrator:
            messages = await orchestrator.get_conversation_content(thread_id)
        
        return create_response(
            "Conversation messages retrieved successfully",
            200,
            {
                "thread_id": thread_id,
                "messages": messages
            }
        )
    except ValueError as e:
        logger.error(f"Invalid thread_id: {str(e)}")
        return create_response("Invalid thread ID", 400, {"error": str(e)})
    except RuntimeError as e:
        logger.error(f"Configuration error: {str(e)}")
        return create_response("Service configuration error", 500, {"error": str(e)})
    except Exception as e:
        logger.error(f"Error retrieving conversation messages: {str(e)}")
        return create_response("Failed to retrieve conversation messages", 500, {"error": str(e)})

@app.delete("/conversations/{thread_id}", tags=["Conversation Management"])
async def delete_conversation(
    thread_id: str,
    user: Optional[SupabaseUser] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    **Delete a conversation**

    Deletes a specific conversation. Users can only delete their own conversations.
    Note: This only deletes the conversation record, not the actual messages in the
    checkpoint database.

    **Authentication:**
    - Requires a valid Supabase JWT token in the Authorization header
    - Format: `Authorization: Bearer <token>`

    **Response Example:**
    ```json
    {
        "message": "Conversation deleted successfully",
        "statusCode": 200,
        "data": {}
    }
    ```
    """
    if not user or not user.email:
        return create_response("Authentication required", 401, {})
    
    logger.info(f"Deleting conversation {thread_id} for user {user.email}")
    
    try:
        conversation = ConversationRepository.get_by_thread_id(db, thread_id)
        
        if not conversation:
            return create_response("Conversation not found", 404, {})
        
        # Verify the conversation belongs to the user
        if conversation.user_email != user.email:
            return create_response("Access denied", 403, {})
        
        ConversationRepository.delete(db, thread_id)
        
        return create_response("Conversation deleted successfully", 200, {})
    except Exception as e:
        logger.error(f"Error deleting conversation: {str(e)}")
        return create_response("Failed to delete conversation", 500, {"error": str(e)})

@app.get("/health", tags=["Health Check"])
def health_check():
    """
    **Health Check Endpoint**

    This endpoint is used to check the health of the API service.

    **Response:**
    - Returns a 200 status code with a message indicating the service is healthy.
    """
    return {"status": "healthy"}

@app.get("/", tags=["Root"])
def root():
    """
    **Root Endpoint**

    Welcome message for the Service API.
    """
    logger.info("Root endpoint accessed")
    return {
        "message": "Welcome to the API of PAKTON",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

# Example of the content of the reply of the /task_status/{task_id} endpoint:
# {'message': 'Task status retrieved', 'statusCode': 200, 'data': {'task_id': '84fe0546-786e-4190-86bb-491980a0a0e1', 'task_status': 'SUCCESS', 'task_response': {'status': 'SUCCESS', 'task_id': '84fe0546-786e-4190-86bb-491980a0a0e1', 'message': 'File existence check completed', 'data': {'exists': False}}}}

# Add startup and shutdown event handlers
@app.on_event("startup")
async def startup_event():
    logger.info("FastAPI application startup completed")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("FastAPI application shutdown initiated")
