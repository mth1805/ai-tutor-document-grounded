"""Chat API router for Phase 8 Grounded RAG Generation and Streaming (C2.6 Async Pipeline)."""
import asyncio
import logging
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import AuthenticatedUser, get_current_user
from app.db.session import get_db, service_role_session
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.message import MessageCreate
from app.services.conversation_service import ConversationService
from app.services.rag_service import RAGService
from app.services.document_reference import DocumentReferenceResolver
from app.services.chat_generation_context import (
    accept_generation_snapshot,
    prepare_generation_context,
)
from app.services.chat_generation_dispatcher import dispatch_generation
from app.services.chat_generation_sse import format_sse, stream_generation_lifecycle
from app.rag.prompt_builder import ChatMode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations/{conversation_id}/chat", tags=["chat"])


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

    # If direct clarification or insufficient evidence: persist user message and assistant message, return completed SSE
    if prep_result["type"] in ("clarification", "insufficient_evidence"):
        user_msg = await ConversationService.create_message(
            db=db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            data=MessageCreate(role="user", content=payload.content),
        )
        reply_content = prep_result["message"]
        asst_msg = await ConversationService.create_message(
            db=db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            data=MessageCreate(role="assistant", content=reply_content, citations=[]),
            generation_status="completed",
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

    # 5. Snapshot acceptance: create generation run and snapshot atomically via service_role RPC
    prepared = prep_result["prepared"]
    generation_id = uuid.uuid4()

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
        )

    # 6. Immediate asynchronous dispatch trigger (fire-and-forget task)
    asyncio.create_task(dispatch_generation(generation_id))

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

        # 3. Call cancel RPC as authenticated user
        # In service_role session bound to user, set claim for request_chat_generation_cancel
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
