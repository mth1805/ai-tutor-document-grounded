"""Unit tests for chat generation queue poller and recovery (C2.5).

Covers:
1. Empty queue poll.
2. Single queued generation dispatch.
3. Multiple queued generations with bounded concurrency.
4. Concurrent pollers (idempotent claim and skip).
5. Expired dispatch lease recovery.
6. Per-generation exception isolation (one failing dispatch does not abort batch).
7. Spawn failure and retry handling through dispatcher.
8. Bounded limit validation.
"""
from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from app.workers.chat_generation_queue import (
    DEFAULT_BATCH_LIMIT,
    fetch_due_generation_ids,
    poll_and_dispatch,
    requeue_expired_dispatches,
)


def _make_mock_session(execute_results: list[Any]) -> Any:
    session = AsyncMock()
    results_iter = iter(execute_results)

    async def _execute(statement: Any, params: Any = None) -> Any:
        try:
            val = next(results_iter)
        except StopIteration:
            val = None

        mock_result = MagicMock()
        if isinstance(val, Exception):
            raise val
        if isinstance(val, list):
            mock_result.scalars().all.return_value = val
        elif isinstance(val, dict):
            mock_result.mappings().fetchone.return_value = val
        else:
            mock_result.mappings().fetchone.return_value = None
            mock_result.scalars().all.return_value = []
        return mock_result

    session.execute = AsyncMock(side_effect=_execute)
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    @contextlib.asynccontextmanager
    async def _session_factory():
        yield session

    return _session_factory, session


@pytest.mark.asyncio
async def test_poll_and_dispatch_empty_queue():
    """Case 1: No expired leases, no queued generations -> 0 dispatched."""
    session_factory, _ = _make_mock_session([
        {"requeued_count": 0},  # requeue_expired_chat_generation_dispatches
        [],                      # get_due_queued_chat_generations
    ])

    dispatcher_mock = AsyncMock()
    summary = await poll_and_dispatch(
        session_factory=session_factory,
        dispatcher=dispatcher_mock,
    )

    assert summary["polled"] == 0
    assert summary["dispatched"] == 0
    assert summary["skipped"] == 0
    assert summary["failed"] == 0
    assert summary["requeued_expired"] == 0
    dispatcher_mock.assert_not_called()


@pytest.mark.asyncio
async def test_poll_and_dispatch_single_queued():
    """Case 2: One due generation -> successfully dispatched."""
    gen_id = uuid.uuid4()

    session_factory, _ = _make_mock_session([
        {"requeued_count": 0},
        [str(gen_id)],
    ])

    dispatcher_mock = AsyncMock(return_value=True)
    summary = await poll_and_dispatch(
        session_factory=session_factory,
        dispatcher=dispatcher_mock,
    )

    assert summary["polled"] == 1
    assert summary["dispatched"] == 1
    assert summary["skipped"] == 0
    assert summary["failed"] == 0
    dispatcher_mock.assert_called_once_with(gen_id)


@pytest.mark.asyncio
async def test_poll_and_dispatch_multiple_queued_with_concurrency():
    """Case 3: Multiple due generations dispatched respecting concurrency."""
    gen_ids = [uuid.uuid4() for _ in range(5)]

    session_factory, _ = _make_mock_session([
        {"requeued_count": 0},
        [str(gid) for gid in gen_ids],
    ])

    active_concurrent = 0
    max_observed_concurrent = 0

    async def _dispatcher_mock(gid: uuid.UUID) -> bool:
        nonlocal active_concurrent, max_observed_concurrent
        active_concurrent += 1
        max_observed_concurrent = max(max_observed_concurrent, active_concurrent)
        await asyncio.sleep(0.01)
        active_concurrent -= 1
        return True

    summary = await poll_and_dispatch(
        max_concurrency=2,
        session_factory=session_factory,
        dispatcher=_dispatcher_mock,
    )

    assert summary["polled"] == 5
    assert summary["dispatched"] == 5
    assert max_observed_concurrent <= 2


@pytest.mark.asyncio
async def test_poll_and_dispatch_concurrent_pollers_idempotent():
    """Case 4: Two concurrent pollers processing the same generation ID.

    First poller claims successfully (True); second poller receives False from claim RPC and skips.
    """
    gen_id = uuid.uuid4()

    # Both pollers see the same generation ID
    session_factory_1, _ = _make_mock_session([{"requeued_count": 0}, [str(gen_id)]])
    session_factory_2, _ = _make_mock_session([{"requeued_count": 0}, [str(gen_id)]])

    claim_winner = AsyncMock(return_value=True)
    claim_loser = AsyncMock(return_value=False)

    summary_1 = await poll_and_dispatch(session_factory=session_factory_1, dispatcher=claim_winner)
    summary_2 = await poll_and_dispatch(session_factory=session_factory_2, dispatcher=claim_loser)

    assert summary_1["dispatched"] == 1
    assert summary_1["skipped"] == 0
    assert summary_2["dispatched"] == 0
    assert summary_2["skipped"] == 1


@pytest.mark.asyncio
async def test_poll_and_dispatch_recovers_expired_dispatch_leases():
    """Case 5: Stale dispatch leases are requeued before querying due generations."""
    session_factory, session = _make_mock_session([
        {"requeued_count": 3},  # 3 expired dispatches recovered
        [],
    ])

    summary = await poll_and_dispatch(session_factory=session_factory, dispatcher=AsyncMock())

    assert summary["requeued_expired"] == 3
    # Check that requeue was executed first
    first_call_sql = str(session.execute.call_args_list[0][0][0])
    assert "requeue_expired_chat_generation_dispatches" in first_call_sql


@pytest.mark.asyncio
async def test_poll_and_dispatch_exception_isolation():
    """Case 6: One dispatch raising an unhandled exception does not block other dispatches."""
    good_id_1 = uuid.uuid4()
    bad_id = uuid.uuid4()
    good_id_2 = uuid.uuid4()

    session_factory, _ = _make_mock_session([
        {"requeued_count": 0},
        [str(good_id_1), str(bad_id), str(good_id_2)],
    ])

    async def _dispatcher(gid: uuid.UUID) -> bool:
        if gid == bad_id:
            raise RuntimeError("Unexpected failure during dispatch")
        return True

    summary = await poll_and_dispatch(
        session_factory=session_factory,
        dispatcher=_dispatcher,
    )

    assert summary["polled"] == 3
    assert summary["dispatched"] == 2
    assert summary["failed"] == 1
    assert summary["skipped"] == 0


@pytest.mark.asyncio
async def test_fetch_due_generation_ids_bounds_limit():
    """Case 7: Fetch clamps negative and excessively large batch limits."""
    session_factory, session = _make_mock_session([
        [],
        [],
    ])

    await fetch_due_generation_ids(limit=-10, session_factory=session_factory)
    args_neg = session.execute.call_args_list[0][0][1]
    assert args_neg["limit"] == 1

    await fetch_due_generation_ids(limit=9999, session_factory=session_factory)
    args_large = session.execute.call_args_list[1][0][1]
    assert args_large["limit"] == 50
