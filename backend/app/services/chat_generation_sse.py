"""Status-based Server-Sent Events (SSE) bridge for asynchronous chat generations (C2.6).

This module streams generation lifecycle events to the client while the worker
executes independently in the background.

Design constraints
------------------
- Only safe lifecycle statuses are emitted:
  * `accepted`
  * `queued`
  * `dispatching`
  * `running`
  * `completed`
  * `incomplete`
  * `failed`
  * `interrupted`
- Raw partial model tokens and prompt internals are never exposed.
- Final assistant response is read exclusively from the database after authoritative
  fenced finalization by `finalize_chat_generation_worker`.
- Subscriber lease is managed via `upsert_chat_generation_subscriber` and released
  in `finally` via `release_chat_generation_subscriber`.
- Non-aggressive polling (0.5s default interval) minimizes DB load.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncGenerator, Callable

from sqlalchemy import text

from app.core.security import AuthenticatedUser
from app.db.session import authenticated_user_session, service_role_session

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_MAX_STREAM_SECONDS = 1800.0
SUBSCRIBER_LEASE_SECONDS = 30
SUBSCRIBER_RENEW_INTERVAL_SECONDS = 12.0


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a typed Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_generation_lifecycle(
    generation_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    initial_event: str = "accepted",
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    max_timeout: float = DEFAULT_MAX_STREAM_SECONDS,
    session_factory: Callable[..., Any] | None = None,
    authenticated_session_factory: Callable[..., Any] | None = None,
) -> AsyncGenerator[str, None]:
    """Stream lifecycle state changes and final response for a chat generation."""
    if not isinstance(user_id, uuid.UUID):
        raise ValueError("A valid verified user_id UUID is required")

    subscriber_id = uuid.uuid4()
    verified_user = AuthenticatedUser(id=user_id, email="")

    def _open_session():
        if session_factory is not None:
            return session_factory()
        return service_role_session(verified_user=verified_user)

    def _open_authenticated_session(bound_user: AuthenticatedUser):
        if authenticated_session_factory is not None:
            return authenticated_session_factory(verified_user=bound_user)
        if session_factory is not None:
            return session_factory()
        return authenticated_user_session(verified_user=bound_user)

    # Send initial event immediately
    yield format_sse(initial_event, {"generation_id": str(generation_id), "status": initial_event})

    last_emitted_state: str = initial_event
    start_time = asyncio.get_running_loop().time()
    last_renew_time = start_time

    # Register initial subscriber lease
    try:
        async with _open_session() as db:
            await db.execute(
                text(
                    "SELECT public.upsert_chat_generation_subscriber("
                    "    :generation_id, :subscriber_id, :lease_seconds"
                    ")"
                ),
                {
                    "generation_id": str(generation_id),
                    "subscriber_id": str(subscriber_id),
                    "lease_seconds": SUBSCRIBER_LEASE_SECONDS,
                },
            )
            await db.commit()
    except Exception as exc:
        logger.warning(
            "chat_sse_initial_subscriber_registration_failed generation_id=%s category=%s",
            generation_id,
            type(exc).__name__,
        )

    try:
        while True:
            now = asyncio.get_running_loop().time()
            if now - start_time > max_timeout:
                logger.warning("chat_sse_timeout generation_id=%s", generation_id)
                yield format_sse(
                    "failed",
                    {
                        "generation_id": str(generation_id),
                        "status": "failed",
                        "error": "The generation timed out before completion.",
                    },
                )
                break

            # Periodically renew subscriber lease
            if now - last_renew_time >= SUBSCRIBER_RENEW_INTERVAL_SECONDS:
                try:
                    async with _open_session() as db:
                        await db.execute(
                            text(
                                "SELECT public.upsert_chat_generation_subscriber("
                                "    :generation_id, :subscriber_id, :lease_seconds"
                                ")"
                            ),
                            {
                                "generation_id": str(generation_id),
                                "subscriber_id": str(subscriber_id),
                                "lease_seconds": SUBSCRIBER_LEASE_SECONDS,
                            },
                        )
                        await db.commit()
                    last_renew_time = now
                except Exception as exc:
                    logger.debug("chat_sse_subscriber_renew_error %s", exc)

            # Query current generation run state
            state_row = None
            try:
                async with _open_session() as db:
                    result = await db.execute(
                        text(
                            "SELECT state, assistant_message_id, cancel_reason, conversation_id, user_id "
                            "FROM public.chat_generation_runs "
                            "WHERE generation_id = :generation_id AND user_id = :user_id"
                        ),
                        {"generation_id": str(generation_id), "user_id": str(user_id)},
                    )
                    state_row = result.mappings().fetchone()
            except Exception as exc:
                logger.warning(
                    "chat_sse_poll_db_error generation_id=%s category=%s",
                    generation_id,
                    type(exc).__name__,
                )
                await asyncio.sleep(poll_interval)
                continue

            if not state_row:
                logger.warning("chat_sse_run_not_found generation_id=%s", generation_id)
                yield format_sse(
                    "failed",
                    {
                        "generation_id": str(generation_id),
                        "status": "failed",
                        "error": "Generation record was not found.",
                    },
                )
                break

            current_state = str(state_row["state"])
            asst_msg_id = state_row["assistant_message_id"]
            run_user_id = state_row.get("user_id") if hasattr(state_row, "get") else None
            run_conversation_id = state_row.get("conversation_id") if hasattr(state_row, "get") else None

            # Terminal states
            if current_state in ("completed", "incomplete", "interrupted", "blocked", "failed", "unverified"):
                if run_user_id is not None and uuid.UUID(str(run_user_id)) != user_id:
                    logger.error(
                        "chat_sse_owner_mismatch generation_id=%s",
                        generation_id,
                    )
                    yield format_sse(
                        "failed",
                        {
                            "generation_id": str(generation_id),
                            "status": "failed",
                            "error": "Unable to verify ownership of the finalized response.",
                            "generation_status": "failed",
                        },
                    )
                    break

                # Fetch finalized message content through an authenticated, RLS-enforced session
                msg_content = ""
                citations: list[dict[str, Any]] = []
                generation_status = current_state
                generation_metadata: dict[str, Any] | None = None
                web_sources: list[dict[str, Any]] = []

                if asst_msg_id:
                    owner_user = AuthenticatedUser(
                        id=uuid.UUID(str(run_user_id)) if run_user_id is not None else user_id,
                        email="",
                    )
                    msg_row = None
                    try:
                        async with _open_authenticated_session(owner_user) as auth_db:
                            if run_conversation_id is not None:
                                msg_result = await auth_db.execute(
                                    text(
                                        "SELECT id, content, citations, generation_status, generation_metadata "
                                        "FROM public.messages "
                                        "WHERE id = :msg_id AND conversation_id = :conversation_id"
                                    ),
                                    {
                                        "msg_id": str(asst_msg_id),
                                        "conversation_id": str(run_conversation_id),
                                    },
                                )
                            else:
                                msg_result = await auth_db.execute(
                                    text(
                                        "SELECT id, content, citations, generation_status, generation_metadata "
                                        "FROM public.messages WHERE id = :msg_id"
                                    ),
                                    {"msg_id": str(asst_msg_id)},
                                )
                            msg_row = msg_result.mappings().fetchone()
                    except Exception as exc:
                        logger.error(
                            "chat_sse_message_fetch_error generation_id=%s category=%s",
                            generation_id,
                            type(exc).__name__,
                        )
                        yield format_sse(
                            "failed",
                            {
                                "generation_id": str(generation_id),
                                "status": "failed",
                                "message_id": str(asst_msg_id),
                                "error": "Unable to retrieve the finalized response. Please reload the conversation.",
                                "generation_status": "failed",
                            },
                        )
                        break

                    if not msg_row:
                        logger.error(
                            "chat_sse_message_not_accessible generation_id=%s",
                            generation_id,
                        )
                        yield format_sse(
                            "failed",
                            {
                                "generation_id": str(generation_id),
                                "status": "failed",
                                "message_id": str(asst_msg_id),
                                "error": "Unable to retrieve the finalized response. Please reload the conversation.",
                                "generation_status": "failed",
                            },
                        )
                        break

                    msg_content = msg_row["content"] or ""
                    raw_citations = msg_row["citations"]
                    if isinstance(raw_citations, list):
                        citations = raw_citations
                    elif isinstance(raw_citations, str):
                        try:
                            citations = json.loads(raw_citations)
                        except Exception:
                            citations = []
                    generation_status = msg_row["generation_status"] or current_state
                    raw_meta = msg_row.get("generation_metadata")
                    if isinstance(raw_meta, dict):
                        generation_metadata = raw_meta
                    elif isinstance(raw_meta, str):
                        try:
                            parsed_meta = json.loads(raw_meta)
                            if isinstance(parsed_meta, dict):
                                generation_metadata = parsed_meta
                        except Exception:
                            generation_metadata = None
                    if generation_metadata and isinstance(generation_metadata.get("web_sources"), list):
                        from app.rag.citation_service import sanitize_web_sources
                        web_sources = sanitize_web_sources(generation_metadata["web_sources"])
                        generation_metadata = {**generation_metadata, "web_sources": web_sources}

                # Map terminal event name distinctly
                used_web_fallback = bool(
                    web_sources
                    or (generation_metadata and generation_metadata.get("used_web_fallback") is True)
                    or (generation_metadata and generation_metadata.get("source_mode") == "web")
                )
                raw_source_mode = (
                    generation_metadata.get("source_mode")
                    if generation_metadata and isinstance(generation_metadata.get("source_mode"), str)
                    else None
                )
                if raw_source_mode in ("document", "web", "hybrid"):
                    source_mode: str | None = raw_source_mode
                elif citations and web_sources:
                    source_mode = "hybrid"
                elif used_web_fallback:
                    source_mode = "web"
                elif citations:
                    source_mode = "document"
                else:
                    source_mode = None
                solver_meta = (
                    generation_metadata.get("solver")
                    if generation_metadata and isinstance(generation_metadata.get("solver"), dict)
                    else None
                )
                summary_meta = (
                    generation_metadata.get("summary")
                    if generation_metadata and isinstance(generation_metadata.get("summary"), dict)
                    else None
                )
                if current_state == "completed":
                    event_name = "completed"
                    payload: dict[str, Any] = {
                        "generation_id": str(generation_id),
                        "status": "completed",
                        "message_id": str(asst_msg_id) if asst_msg_id else None,
                        "content": msg_content,
                        "citations": citations,
                        "web_sources": web_sources,
                        "used_web_fallback": used_web_fallback,
                        "generation_status": generation_status,
                    }
                    if source_mode is not None:
                        payload["source_mode"] = source_mode
                    if solver_meta is not None:
                        payload["solver"] = solver_meta
                    if summary_meta is not None:
                        payload["summary"] = summary_meta
                    if generation_metadata is not None:
                        payload["generation_metadata"] = generation_metadata
                elif current_state == "incomplete":
                    event_name = "incomplete"
                    payload = {
                        "generation_id": str(generation_id),
                        "status": "incomplete",
                        "message_id": str(asst_msg_id) if asst_msg_id else None,
                        "content": msg_content,
                        "citations": citations,
                        "web_sources": web_sources,
                        "used_web_fallback": used_web_fallback,
                        "generation_status": "incomplete",
                    }
                    if source_mode is not None:
                        payload["source_mode"] = source_mode
                    if solver_meta is not None:
                        payload["solver"] = solver_meta
                    if summary_meta is not None:
                        payload["summary"] = summary_meta
                    if generation_metadata is not None:
                        payload["generation_metadata"] = generation_metadata
                elif current_state == "interrupted":
                    event_name = "interrupted"
                    payload = {
                        "generation_id": str(generation_id),
                        "status": "interrupted",
                        "message_id": str(asst_msg_id) if asst_msg_id else None,
                        "content": msg_content,
                        "citations": citations,
                        "web_sources": web_sources,
                        "used_web_fallback": used_web_fallback,
                        "generation_status": "interrupted",
                    }
                    if source_mode is not None:
                        payload["source_mode"] = source_mode
                    if solver_meta is not None:
                        payload["solver"] = solver_meta
                    if summary_meta is not None:
                        payload["summary"] = summary_meta
                    if generation_metadata is not None:
                        payload["generation_metadata"] = generation_metadata
                else:
                    event_name = "failed"
                    payload = {
                        "generation_id": str(generation_id),
                        "status": "failed",
                        "message_id": str(asst_msg_id) if asst_msg_id else None,
                        "content": msg_content,
                        "citations": citations,
                        "error": msg_content or "The response could not be generated. Please try again.",
                        "generation_status": current_state,
                    }
                    if solver_meta is not None:
                        payload["solver"] = solver_meta
                    if summary_meta is not None:
                        payload["summary"] = summary_meta
                    if generation_metadata is not None:
                        payload["generation_metadata"] = generation_metadata

                yield format_sse(event_name, payload)
                break

            # In-flight state change
            if current_state != last_emitted_state:
                last_emitted_state = current_state
                if current_state == "cancel_requested":
                    yield format_sse(
                        "status",
                        {
                            "generation_id": str(generation_id),
                            "status": "cancel_requested",
                            "message": "Stopping generation...",
                        },
                    )
                else:
                    event_name = "running" if current_state == "running" else (
                        "dispatching" if current_state == "dispatching" else "queued"
                    )
                    yield format_sse(
                        event_name,
                        {
                            "generation_id": str(generation_id),
                            "status": current_state,
                        },
                    )

            await asyncio.sleep(poll_interval)

    finally:
        # Release subscriber lease on stream termination or disconnect
        try:
            async with _open_session() as db:
                await db.execute(
                    text(
                        "SELECT public.release_chat_generation_subscriber("
                        "    :generation_id, :subscriber_id"
                        ")"
                    ),
                    {
                        "generation_id": str(generation_id),
                        "subscriber_id": str(subscriber_id),
                    },
                )
                await db.commit()
            logger.info("chat_sse_subscriber_released generation_id=%s", generation_id)
        except Exception as exc:
            logger.warning(
                "chat_sse_subscriber_release_error generation_id=%s category=%s",
                generation_id,
                type(exc).__name__,
            )
