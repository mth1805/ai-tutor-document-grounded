"""Chat API router for Phase 8 Grounded RAG Generation and Streaming (C2.6 Async Pipeline)."""
import asyncio
import logging
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import request_id_context
from app.core.security import AuthenticatedUser, get_current_user
from app.db.session import get_db, service_role_session
from app.models.message import Message
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.message import MessageCreate
from app.services.conversation_service import (
    ActiveGenerationConflictError,
    ConversationService,
)
from app.services.rag_service import RAGService
from app.services.document_reference import DocumentReferenceResolver
from app.services.chat_generation_context import (
    SnapshotPreparationError,
    accept_generation_snapshot,
    prepare_generation_context,
)
from app.services.chat_generation_dispatcher import dispatch_generation
from app.services.chat_generation_sse import format_sse, stream_generation_lifecycle
from app.rag.prompt_builder import ChatMode

logger = logging.getLogger(__name__)
_DEFAULT_SERVICE_ROLE_SESSION = service_role_session
_BACKGROUND_DISPATCH_TASKS: set[asyncio.Task] = set()

router = APIRouter(prefix="/conversations/{conversation_id}/chat", tags=["chat"])


_SNAPSHOT_AUTHORIZATION_42501_MESSAGES: tuple[str, ...] = (
    "conversation not found or unauthorized",
    "workspace not found or unauthorized",
    "workspace does not match conversation",
    "selected document not found or unauthorized",
    "snapshot evidence is not an authorized stored chunk",
)
_CANCEL_AUTHORIZATION_42501_MESSAGES: tuple[str, ...] = (
    "generation not found",
)


def _dbapi_sqlstate(exc: BaseException) -> Optional[str]:
    orig = getattr(exc, "orig", None)
    return getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)


def _dbapi_primary_message(exc: BaseException) -> str:
    """Extract a short, sanitized primary PostgreSQL error message without SQL/params."""
    orig = getattr(exc, "orig", None)
    cause = getattr(orig, "__cause__", None) if orig is not None else None
    raw = (
        getattr(cause, "message", None)
        or getattr(orig, "message", None)
        or (str(orig) if orig is not None else "")
    )
    first_line = str(raw).splitlines()[0].strip() if raw else ""
    if len(first_line) > 200:
        return first_line[:200] + "..."
    return first_line


def _is_expected_authorization_42501(
    primary_message: str,
    allowed_markers: tuple[str, ...],
) -> bool:
    lowered = primary_message.lower()
    return any(marker in lowered for marker in allowed_markers)


def _schedule_dispatch(generation_id: uuid.UUID) -> asyncio.Task:
    """Schedule immediate background dispatch with strong task retention and safe error logging."""
    task = asyncio.create_task(dispatch_generation(generation_id))
    _BACKGROUND_DISPATCH_TASKS.add(task)

    def _on_done(done_task: asyncio.Task) -> None:
        _BACKGROUND_DISPATCH_TASKS.discard(done_task)
        if done_task.cancelled():
            return
        exc = done_task.exception()
        if exc is not None:
            logger.warning(
                "chat_generation_background_dispatch_error generation_id=%s category=%s",
                generation_id,
                type(exc).__name__,
            )

    task.add_done_callback(_on_done)
    return task


async def _persist_direct_reply_messages(
    db: Optional[AsyncSession],
    conversation_id: uuid.UUID,
    current_user: AuthenticatedUser,
    user_content: str,
    assistant_content: str,
    *,
    assistant_generation_status: str,
    assistant_generation_metadata: Optional[dict] = None,
) -> tuple[Message, Message]:
    """Atomically fence active generations and persist a direct-reply message pair."""
    user_data = MessageCreate(role="user", content=user_content)
    assistant_data = MessageCreate(role="assistant", content=assistant_content, citations=[])
    try:
        if db is None and service_role_session is _DEFAULT_SERVICE_ROLE_SESSION:
            pair = await ConversationService.create_direct_reply_message_pair(
                service_db=None,
                conversation_id=conversation_id,
                current_user=current_user,
                user_data=user_data,
                assistant_data=assistant_data,
                assistant_generation_status=assistant_generation_status,
                assistant_generation_metadata=assistant_generation_metadata,
            )
        else:
            async with service_role_session(verified_user=current_user) as service_db:
                pair = await ConversationService.create_direct_reply_message_pair(
                    service_db=service_db,
                    conversation_id=conversation_id,
                    current_user=current_user,
                    user_data=user_data,
                    assistant_data=assistant_data,
                    assistant_generation_status=assistant_generation_status,
                    assistant_generation_metadata=assistant_generation_metadata,
                )
    except ActiveGenerationConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if pair is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found or unauthorized.",
        )
    return pair


@router.post(
    "",
    summary="Stream Grounded AI Tutor Response",
    description=(
        "Asynchronously accepts an immutable generation snapshot, triggers background worker dispatch, "
        "and streams lifecycle events to the client over Server-Sent Events (SSE)."
    ),
)
async def stream_chat_message(
    conversation_id: uuid.UUID,
    payload: ChatRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Optional[AsyncSession] = Depends(get_db),
) -> StreamingResponse:
    """Streams grounded response lifecycle for a user query."""
    # 1. Authorize: verify conversation exists and belongs to current user
    conversation = await ConversationService.get_conversation(db, conversation_id, current_user.id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found or unauthorized.",
        )

    # 2. Validate workspace consistency
    if payload.workspace_id and payload.workspace_id != conversation.workspace_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Specified workspace does not match conversation.",
        )

    # 3. Validate chat mode server-side
    try:
        ChatMode.from_str(payload.chat_mode)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve),
        )

    selected_id = payload.document_id or (
        None if DocumentReferenceResolver.has_explicit_filename(payload.content)
        else payload.active_document_id
    )
    if selected_id:
        await DocumentReferenceResolver.validate_id(db, selected_id, conversation.workspace_id, current_user.id)

    # 4. Prepare generation context & validate evidence
    prep_result = await prepare_generation_context(
        db,
        conversation_id=conversation_id,
        user_id=current_user.id,
        query=payload.content,
        chat_mode_str=payload.chat_mode,
        workspace_id=conversation.workspace_id,
        document_id=payload.document_id,
        active_document_id=payload.active_document_id,
    )

    # If direct clarification or deterministic insufficient evidence: fence active generation and persist atomically
    if prep_result["type"] in ("clarification", "insufficient_evidence"):
        reply_content = prep_result["message"]
        _, asst_msg = await _persist_direct_reply_messages(
            db=db,
            conversation_id=conversation_id,
            current_user=current_user,
            user_content=payload.content,
            assistant_content=reply_content,
            assistant_generation_status="completed",
        )

        async def _direct_stream():
            dummy_gen_id = str(uuid.uuid4())
            yield format_sse("accepted", {"generation_id": dummy_gen_id, "status": "accepted"})
            yield format_sse(
                "completed",
                {
                    "generation_id": dummy_gen_id,
                    "status": "completed",
                    "message_id": str(asst_msg.id),
                    "content": reply_content,
                    "citations": [],
                    "generation_status": "completed",
                },
            )

        return StreamingResponse(
            _direct_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # If web search fallback or whole-document summary preparation failed: fence active generation and persist atomically
    if prep_result["type"] in ("web_search_failed", "web_search_empty", "summary_failed"):
        reply_content = prep_result["message"]
        failure_metadata = (
            {"error_type": prep_result["error_type"]}
            if prep_result.get("error_type")
            else None
        )
        _, asst_msg = await _persist_direct_reply_messages(
            db=db,
            conversation_id=conversation_id,
            current_user=current_user,
            user_content=payload.content,
            assistant_content=reply_content,
            assistant_generation_status="failed",
            assistant_generation_metadata=failure_metadata,
        )

        async def _web_fallback_failed_stream():
            dummy_gen_id = str(uuid.uuid4())
            yield format_sse("accepted", {"generation_id": dummy_gen_id, "status": "accepted"})
            failed_payload = {
                "generation_id": dummy_gen_id,
                "status": "failed",
                "message_id": str(asst_msg.id),
                "content": reply_content,
                "citations": [],
                "error": reply_content,
                "generation_status": "failed",
            }
            if failure_metadata is not None:
                failed_payload["generation_metadata"] = failure_metadata
            yield format_sse("failed", failed_payload)

        return StreamingResponse(
            _web_fallback_failed_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # 5. Snapshot acceptance: create generation run and snapshot atomically via service_role RPC
    prepared = prep_result["prepared"]
    generation_id = uuid.uuid4()

    try:
        async with service_role_session(verified_user=current_user) as service_db:
            await accept_generation_snapshot(
                service_db,
                generation_id=generation_id,
                conversation_id=conversation_id,
                current_user=current_user,
                expected_conversation_version=conversation.conversation_version,
                fingerprint=prep_result["fingerprint"],
                content=payload.content,
                normalized_mode=prep_result["normalized_mode"],
                workspace_id=conversation.workspace_id,
                document_id=payload.document_id,
                active_document_id=payload.active_document_id,
                prepared=prepared,
                resolved_document_id=prep_result.get("resolved_document_id"),
            )
    except ActiveGenerationConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except SnapshotPreparationError as exc:
        payload_dict = prepared.payload if isinstance(getattr(prepared, "payload", None), dict) else {}
        resolved_ref = payload_dict.get("resolved_document_references") or {}
        logger.warning(
            "chat_snapshot_preparation_rejected request_id=%s stage=accept_generation_snapshot "
            "conversation_id=%s workspace_id=%s generation_id=%s generation_path=%s "
            "has_document_id=%s has_active_document_id=%s has_resolved_document_id=%s "
            "has_snapshot_resolved_doc_id=%s reason=%r",
            request_id_context.get(),
            conversation_id,
            conversation.workspace_id,
            generation_id,
            payload_dict.get("generation_path", "unknown"),
            payload.document_id is not None,
            payload.active_document_id is not None,
            prep_result.get("resolved_document_id") is not None,
            resolved_ref.get("document_id") is not None,
            str(exc)[:200],
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except DBAPIError as exc:
        sqlstate = _dbapi_sqlstate(exc)
        primary_msg = _dbapi_primary_message(exc)
        err_text = str(exc)
        req_id = request_id_context.get()
        exc_class = type(getattr(exc, "orig", exc)).__name__
        payload_dict = prepared.payload if isinstance(getattr(prepared, "payload", None), dict) else {}
        gen_path = payload_dict.get("generation_path", "unknown")
        evidence_count = len(payload_dict.get("evidence") or [])

        if sqlstate == "PZ001" or "ACTIVE_GENERATION_EXISTS" in err_text:
            logger.warning(
                "chat_snapshot_acceptance_conflict request_id=%s stage=accept_generation_snapshot "
                "rpc=create_chat_generation_with_snapshot sqlstate=%s exception_class=%s "
                "conversation_id=%s workspace_id=%s generation_id=%s",
                req_id, sqlstate, exc_class, conversation_id, conversation.workspace_id, generation_id,
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An active generation is already in progress for this conversation.",
            ) from exc
        if sqlstate == "40001" or "STALE_CONVERSATION_CONTEXT" in err_text:
            logger.warning(
                "chat_snapshot_acceptance_stale_context request_id=%s stage=accept_generation_snapshot "
                "rpc=create_chat_generation_with_snapshot sqlstate=%s exception_class=%s "
                "conversation_id=%s workspace_id=%s generation_id=%s",
                req_id, sqlstate, exc_class, conversation_id, conversation.workspace_id, generation_id,
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Conversation changed while preparing response. Please retry.",
            ) from exc
        if sqlstate == "23505":
            logger.warning(
                "chat_snapshot_acceptance_duplicate request_id=%s stage=accept_generation_snapshot "
                "rpc=create_chat_generation_with_snapshot sqlstate=%s exception_class=%s "
                "conversation_id=%s workspace_id=%s generation_id=%s",
                req_id, sqlstate, exc_class, conversation_id, conversation.workspace_id, generation_id,
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A conflicting generation request is already recorded. Please retry.",
            ) from exc
        if sqlstate == "42501":
            if _is_expected_authorization_42501(primary_msg, _SNAPSHOT_AUTHORIZATION_42501_MESSAGES):
                logger.warning(
                    "chat_snapshot_acceptance_unauthorized request_id=%s stage=accept_generation_snapshot "
                    "rpc=create_chat_generation_with_snapshot sqlstate=%s exception_class=%s "
                    "conversation_id=%s workspace_id=%s generation_id=%s generation_path=%s "
                    "evidence_count=%d has_document_id=%s has_active_document_id=%s pg_error=%r",
                    req_id, sqlstate, exc_class, conversation_id, conversation.workspace_id,
                    generation_id, gen_path, evidence_count,
                    payload.document_id is not None, payload.active_document_id is not None,
                    primary_msg,
                )
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Conversation or selected document not found or unauthorized.",
                ) from exc
            logger.error(
                "chat_snapshot_acceptance_db_permission_error request_id=%s stage=accept_generation_snapshot "
                "rpc=create_chat_generation_with_snapshot sqlstate=%s exception_class=%s "
                "conversation_id=%s workspace_id=%s generation_id=%s generation_path=%s "
                "evidence_count=%d has_document_id=%s has_active_document_id=%s pg_error=%r",
                req_id, sqlstate, exc_class, conversation_id, conversation.workspace_id,
                generation_id, gen_path, evidence_count,
                payload.document_id is not None, payload.active_document_id is not None,
                primary_msg,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to start chat generation due to an internal error. Please try again.",
            ) from exc
        logger.error(
            "chat_snapshot_acceptance_db_error request_id=%s stage=accept_generation_snapshot "
            "rpc=create_chat_generation_with_snapshot sqlstate=%s exception_class=%s "
            "conversation_id=%s workspace_id=%s generation_id=%s pg_error=%r",
            req_id, sqlstate, exc_class, conversation_id, conversation.workspace_id,
            generation_id, primary_msg,
        )
        raise

    # 6. Immediate asynchronous dispatch trigger (retained background task; poller recovers on failure)
    _schedule_dispatch(generation_id)

    # 7. Return status-based SSE stream
    stream_generator = stream_generation_lifecycle(
        generation_id=generation_id,
        user_id=current_user.id,
    )

    return StreamingResponse(
        stream_generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/{generation_id}/cancel",
    summary="Cancel In-Flight Chat Generation",
    description="Requests cancellation of an accepted or running chat generation run.",
)
async def cancel_chat_generation(
    conversation_id: uuid.UUID,
    generation_id: uuid.UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Optional[AsyncSession] = Depends(get_db),
) -> dict:
    """Cancels a chat generation run."""
    # 1. Authorize conversation ownership
    conversation = await ConversationService.get_conversation(db, conversation_id, current_user.id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found or unauthorized.",
        )

    # 2. Verify generation exists and belongs to conversation + user
    async with service_role_session(verified_user=current_user) as service_db:
        res = await service_db.execute(
            text(
                "SELECT generation_id, conversation_id, user_id, state "
                "FROM public.chat_generation_runs "
                "WHERE generation_id = :generation_id"
            ),
            {"generation_id": str(generation_id)},
        )
        row = res.mappings().fetchone()
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Generation run not found.",
            )
        if row["user_id"] != current_user.id or row["conversation_id"] != conversation_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Unauthorized access to generation run.",
            )

        # 3. Call cancel RPC as verified user (service_role_session binds JWT sub)
        try:
            await service_db.execute(
                text("SELECT set_config('request.jwt.claim.sub', :user_id, true)"),
                {"user_id": str(current_user.id)},
            )
            cancel_res = await service_db.execute(
                text("SELECT * FROM public.request_chat_generation_cancel(:generation_id)"),
                {"generation_id": str(generation_id)},
            )
            cancel_row = cancel_res.mappings().fetchone()
            await service_db.commit()
        except DBAPIError as exc:
            await service_db.rollback()
            sqlstate = _dbapi_sqlstate(exc)
            primary_msg = _dbapi_primary_message(exc)
            req_id = request_id_context.get()
            exc_class = type(getattr(exc, "orig", exc)).__name__
            if sqlstate == "42501":
                if _is_expected_authorization_42501(primary_msg, _CANCEL_AUTHORIZATION_42501_MESSAGES):
                    logger.warning(
                        "chat_cancel_unauthorized request_id=%s stage=request_chat_generation_cancel "
                        "rpc=request_chat_generation_cancel sqlstate=%s exception_class=%s "
                        "conversation_id=%s generation_id=%s",
                        req_id, sqlstate, exc_class, conversation_id, generation_id,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Generation run not found.",
                    ) from exc
                logger.error(
                    "chat_cancel_db_permission_error request_id=%s stage=request_chat_generation_cancel "
                    "rpc=request_chat_generation_cancel sqlstate=%s exception_class=%s "
                    "conversation_id=%s generation_id=%s pg_error=%r",
                    req_id, sqlstate, exc_class, conversation_id, generation_id, primary_msg,
                )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Unable to cancel chat generation due to an internal error. Please try again.",
                ) from exc
            logger.error(
                "chat_cancel_db_error request_id=%s stage=request_chat_generation_cancel "
                "rpc=request_chat_generation_cancel sqlstate=%s exception_class=%s "
                "conversation_id=%s generation_id=%s pg_error=%r",
                req_id, sqlstate, exc_class, conversation_id, generation_id, primary_msg,
            )
            raise

        state = cancel_row["state"] if cancel_row else "cancel_requested"
        asst_id = cancel_row["assistant_message_id"] if cancel_row else None

        return {
            "generation_id": str(generation_id),
            "status": state,
            "assistant_message_id": str(asst_id) if asst_id else None,
        }


@router.post(
    "/sync",
    response_model=ChatResponse,
    summary="Synchronous Grounded AI Tutor Response",
    description="Executes grounded RAG generation non-streamed (for testing and benchmarks).",
)
async def sync_chat_message(
    conversation_id: uuid.UUID,
    payload: ChatRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Optional[AsyncSession] = Depends(get_db),
) -> ChatResponse:
    """Non-streaming generation returning the complete assembled assistant response."""
    conversation = await ConversationService.get_conversation(db, conversation_id, current_user.id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found or unauthorized.",
        )

    if payload.workspace_id and payload.workspace_id != conversation.workspace_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Specified workspace does not match conversation.",
        )

    try:
        ChatMode.from_str(payload.chat_mode)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve),
        )

    selected_id = payload.document_id or (
        None if DocumentReferenceResolver.has_explicit_filename(payload.content)
        else payload.active_document_id
    )
    if selected_id:
        await DocumentReferenceResolver.validate_id(db, selected_id, conversation.workspace_id, current_user.id)

    result = await RAGService.generate_chat(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
        query=payload.content,
        chat_mode_str=payload.chat_mode,
        workspace_id=payload.workspace_id,
        document_id=payload.document_id,
        active_document_id=payload.active_document_id,
    )

    return ChatResponse(
        message_id=result.get("message_id"),
        conversation_id=conversation_id,
        content=result.get("content", ""),
        citations=result.get("citations", []),
        has_sufficient_evidence=result.get("has_sufficient_evidence", True),
        solver=result.get("solver"),
        generation_status=result.get("generation_status"),
        generation_metadata=result.get("generation_metadata"),
    )
