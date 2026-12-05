"""Durable queue poller and recovery worker for chat generations (C2.5).

This module coordinates claiming, dispatching, and stale-lease recovery for chat generations.

Design constraints
------------------
- Queue-control RPCs run strictly through internal service-role database sessions.
- No direct SQL UPDATE/INSERT on chat_generation_runs; all state transitions
  flow through authoritative database RPCs:
  * `requeue_expired_chat_generation_dispatches` for expired dispatch lease recovery
  * `recover_stale_chat_generation` for expired worker lease recovery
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
DEFAULT_STALE_WORKER_LIMIT = 50
MAX_STALE_WORKER_LIMIT = 100
DEFAULT_DISCONNECT_RECONCILE_LIMIT = 50
MAX_DISCONNECT_RECONCILE_LIMIT = 100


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


async def fetch_stale_worker_candidates(
    limit: int = DEFAULT_STALE_WORKER_LIMIT,
    *,
    session_factory: Callable[..., Any] = service_role_session,
) -> list[tuple[uuid.UUID, uuid.UUID, int]]:
    """Query generations in running/cancel_requested state whose worker lease has expired."""
    bounded_limit = max(1, min(limit, MAX_STALE_WORKER_LIMIT))
    async with session_factory() as db:
        result = await db.execute(
            text(
                "SELECT generation_id, worker_token, worker_epoch "
                "  FROM public.chat_generation_runs "
                " WHERE state IN ('running', 'cancel_requested') "
                "   AND worker_token IS NOT NULL "
                "   AND worker_lease_expires_at IS NOT NULL "
                "   AND worker_lease_expires_at <= clock_timestamp() "
                " ORDER BY worker_lease_expires_at ASC "
                " LIMIT :limit"
            ),
            {"limit": bounded_limit},
        )
        rows = result.mappings().fetchall()
    candidates: list[tuple[uuid.UUID, uuid.UUID, int]] = []
    for row in rows:
        try:
            candidates.append((
                uuid.UUID(str(row["generation_id"])),
                uuid.UUID(str(row["worker_token"])),
                int(row["worker_epoch"]),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "chat_generation_stale_candidate_invalid category=%s",
                type(exc).__name__,
            )
    return candidates


async def recover_stale_running_workers(
    limit: int = DEFAULT_STALE_WORKER_LIMIT,
    *,
    session_factory: Callable[..., Any] = service_role_session,
) -> int:
    """Recover generations whose worker crashed or abandoned execution and lease expired."""
    candidates = await fetch_stale_worker_candidates(limit=limit, session_factory=session_factory)
    if not candidates:
        return 0

    recovered_count = 0
    for gen_id, token, epoch in candidates:
        try:
            async with session_factory() as db:
                result = await db.execute(
                    text(
                        "SELECT public.recover_stale_chat_generation("
                        "    :generation_id, :worker_token, :worker_epoch"
                        ") AS message_id"
                    ),
                    {
                        "generation_id": str(gen_id),
                        "worker_token": str(token),
                        "worker_epoch": epoch,
                    },
                )
                row = result.mappings().fetchone()
                await db.commit()
            if row and row["message_id"] is not None:
                recovered_count += 1
                logger.info(
                    "chat_generation_stale_worker_recovered generation_id=%s message_id=%s",
                    gen_id,
                    row["message_id"],
                )
        except Exception as exc:
            logger.warning(
                "chat_generation_stale_worker_recovery_error generation_id=%s category=%s",
                gen_id,
                type(exc).__name__,
            )

    return recovered_count


async def fetch_disconnected_generation_candidates(
    limit: int = DEFAULT_DISCONNECT_RECONCILE_LIMIT,
    *,
    session_factory: Callable[..., Any] = service_role_session,
) -> list[uuid.UUID]:
    """Query active generations whose disconnect grace window has elapsed."""
    bounded_limit = max(1, min(limit, MAX_DISCONNECT_RECONCILE_LIMIT))
    async with session_factory() as db:
        result = await db.execute(
            text(
                "SELECT generation_id "
                "  FROM public.chat_generation_runs "
                " WHERE state IN ('queued', 'dispatching', 'running') "
                "   AND disconnect_grace_started_at IS NOT NULL "
                "   AND disconnect_grace_started_at <= clock_timestamp() - interval '15 seconds' "
                " ORDER BY disconnect_grace_started_at ASC "
                " LIMIT :limit"
            ),
            {"limit": bounded_limit},
        )
        rows = result.scalars().all()
    candidates: list[uuid.UUID] = []
    for row in rows:
        try:
            candidates.append(uuid.UUID(str(row)))
        except (TypeError, ValueError) as exc:
            logger.warning(
                "chat_generation_disconnect_candidate_invalid category=%s",
                type(exc).__name__,
            )
    return candidates


async def reconcile_disconnected_generations(
    limit: int = DEFAULT_DISCONNECT_RECONCILE_LIMIT,
    *,
    session_factory: Callable[..., Any] = service_role_session,
) -> int:
    """Cancel/interrupt active generations whose subscribers have all disconnected past grace."""
    candidates = await fetch_disconnected_generation_candidates(
        limit=limit, session_factory=session_factory
    )
    if not candidates:
        return 0

    reconciled_count = 0
    for gen_id in candidates:
        try:
            async with session_factory() as db:
                result = await db.execute(
                    text(
                        "SELECT public.reconcile_chat_generation_disconnect("
                        "    :generation_id"
                        ") AS outcome"
                    ),
                    {"generation_id": str(gen_id)},
                )
                row = result.mappings().fetchone()
                await db.commit()
            outcome = str(row["outcome"]) if row and row["outcome"] is not None else ""
            if outcome in ("interrupted", "cancel_requested"):
                reconciled_count += 1
                logger.info(
                    "chat_generation_disconnect_reconciled generation_id=%s outcome=%s",
                    gen_id,
                    outcome,
                )
        except Exception as exc:
            logger.warning(
                "chat_generation_disconnect_reconcile_error generation_id=%s category=%s",
                gen_id,
                type(exc).__name__,
            )
    return reconciled_count


async def poll_and_dispatch(
    *,
    limit: int = DEFAULT_BATCH_LIMIT,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    session_factory: Callable[..., Any] = service_role_session,
    dispatcher: Callable[[uuid.UUID], Any] = dispatch_generation,
) -> dict[str, int]:
    """Poll for due queued generations, recover stale leases, and dispatch with bounded concurrency.

    Returns a summary dict with counts:
    - ``requeued_expired``: count of stale dispatch leases reclaimed
    - ``recovered_stale``: count of expired running worker leases recovered
    - ``reconciled_disconnected``: count of abandoned subscriber generations reconciled
    - ``polled``: count of due generation IDs fetched
    - ``dispatched``: count of generations successfully claimed & spawned
    - ``skipped``: count of generations that were not claimed (already running/dispatched)
    - ``failed``: count of dispatch attempts that encountered unhandled exceptions
    """
    requeued = await requeue_expired_dispatches(session_factory=session_factory)
    recovered_stale = await recover_stale_running_workers(session_factory=session_factory)
    reconciled_disconnected = await reconcile_disconnected_generations(
        session_factory=session_factory
    )

    due_ids = await fetch_due_generation_ids(limit=limit, session_factory=session_factory)
    if not due_ids:
        return {
            "requeued_expired": requeued,
            "recovered_stale": recovered_stale,
            "reconciled_disconnected": reconciled_disconnected,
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
        "recovered_stale": recovered_stale,
        "reconciled_disconnected": reconciled_disconnected,
        "polled": len(due_ids),
        "dispatched": dispatched_count,
        "skipped": skipped_count,
        "failed": failed_count,
    }
    logger.info(
        "chat_generation_poll_batch_finished polled=%d dispatched=%d skipped=%d failed=%d recovered_stale=%d reconciled_disconnected=%d",
        summary["polled"],
        summary["dispatched"],
        summary["skipped"],
        summary["failed"],
        summary["recovered_stale"],
        summary["reconciled_disconnected"],
    )
    return summary
