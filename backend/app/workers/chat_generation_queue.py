"""Durable queue poller and recovery worker for chat generations (C2.5).

This module coordinates claiming and dispatching due queued chat generations.

Design constraints
------------------
- Queue-control RPCs run strictly through internal service-role database sessions.
- No direct SQL UPDATE/INSERT on chat_generation_runs; all state transitions
  flow through authoritative database RPCs:
  * `requeue_expired_chat_generation_dispatches` for expired dispatch lease recovery
  * `get_due_queued_chat_generations` for query of eligible queued runs
  * `dispatch_generation` (which invokes `claim_chat_generation_dispatch`)
- Concurrency and batch size are strictly bounded to prevent resource exhaustion.
- Per-generation exception isolation ensures one failing dispatch never halts
  the polling batch.
- Structured logging contains identifiers and statuses only; never prompt text,
  user credentials, or secrets.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Callable, Sequence

from sqlalchemy import text

from app.db.session import service_role_session
from app.services.chat_generation_dispatcher import dispatch_generation

logger = logging.getLogger(__name__)

DEFAULT_BATCH_LIMIT = 10
DEFAULT_CONCURRENCY = 5
MAX_BATCH_LIMIT = 50


async def fetch_due_generation_ids(
    limit: int = DEFAULT_BATCH_LIMIT,
    *,
    session_factory: Callable[..., Any] = service_role_session,
) -> list[uuid.UUID]:
    """Query due queued generations eligible for dispatch."""
    bounded_limit = max(1, min(limit, MAX_BATCH_LIMIT))
    async with session_factory() as db:
        result = await db.execute(
            text(
                "SELECT generation_id FROM public.get_due_queued_chat_generations("
                "    :limit"
                ")"
            ),
            {"limit": bounded_limit},
        )
        rows = result.scalars().all()
    return [uuid.UUID(str(row)) for row in rows]


async def requeue_expired_dispatches(
    limit: int = 50,
    *,
    session_factory: Callable[..., Any] = service_role_session,
) -> int:
    """Recover generations whose dispatch lease expired without worker claim."""
    async with session_factory() as db:
        result = await db.execute(
            text(
                "SELECT public.requeue_expired_chat_generation_dispatches("
                "    :limit"
                ") AS requeued_count"
            ),
            {"limit": max(1, min(limit, 100))},
        )
        row = result.mappings().fetchone()
        await db.commit()
    count = int(row["requeued_count"]) if row and row["requeued_count"] is not None else 0
    if count > 0:
        logger.info("chat_generation_expired_dispatches_requeued count=%d", count)
    return count


async def poll_and_dispatch(
    *,
    limit: int = DEFAULT_BATCH_LIMIT,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    session_factory: Callable[..., Any] = service_role_session,
    dispatcher: Callable[[uuid.UUID], Any] = dispatch_generation,
) -> dict[str, int]:
    """Poll for due queued generations and dispatch them with bounded concurrency.

    Returns a summary dict with counts:
    - ``requeued_expired``: count of stale dispatch leases reclaimed
    - ``polled``: count of due generation IDs fetched
    - ``dispatched``: count of generations successfully claimed & spawned
    - ``skipped``: count of generations that were not claimed (already running/dispatched)
    - ``failed``: count of dispatch attempts that encountered unhandled exceptions
    """
    requeued = await requeue_expired_dispatches(session_factory=session_factory)

    due_ids = await fetch_due_generation_ids(limit=limit, session_factory=session_factory)
    if not due_ids:
        return {
            "requeued_expired": requeued,
            "polled": 0,
            "dispatched": 0,
            "skipped": 0,
            "failed": 0,
        }

    logger.info(
        "chat_generation_poll_batch_started count=%d max_concurrency=%d",
        len(due_ids),
        max_concurrency,
    )

    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    dispatched_count = 0
    skipped_count = 0
    failed_count = 0

    async def _safe_dispatch(gen_id: uuid.UUID) -> None:
        nonlocal dispatched_count, skipped_count, failed_count
        async with semaphore:
            try:
                success = await dispatcher(gen_id)
                if success:
                    dispatched_count += 1
                else:
                    skipped_count += 1
            except Exception as exc:
                failed_count += 1
                logger.warning(
                    "chat_generation_poll_dispatch_error generation_id=%s category=%s",
                    gen_id,
                    type(exc).__name__,
                )

    await asyncio.gather(*(_safe_dispatch(gid) for gid in due_ids))

    summary = {
        "requeued_expired": requeued,
        "polled": len(due_ids),
        "dispatched": dispatched_count,
        "skipped": skipped_count,
        "failed": failed_count,
    }
    logger.info(
        "chat_generation_poll_batch_finished polled=%d dispatched=%d skipped=%d failed=%d",
        summary["polled"],
        summary["dispatched"],
        summary["skipped"],
        summary["failed"],
    )
    return summary
