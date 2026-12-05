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
    DEFAULT_STALE_WORKER_LIMIT,
    fetch_due_generation_ids,
    fetch_stale_worker_candidates,
    poll_and_dispatch,
    recover_stale_running_workers,
    requeue_expired_dispatches,
)


def _make_mock_session(execute_results: list[Any]) -> Any:
    session = AsyncMock()
    results_list = list(execute_results)
    idx = 0

    async def _execute(statement: Any, params: Any = None) -> Any:
        nonlocal idx
        sql = str(statement)
        mock_result = MagicMock()

        # Check if this is the stale worker candidates query
        if "worker_lease_expires_at" in sql and "chat_generation_runs" in sql:
            if idx < len(results_list) and isinstance(results_list[idx], list) and (
                len(results_list[idx]) == 0 or isinstance(results_list[idx][0], dict)
            ):
                val = results_list[idx]
                idx += 1
                mock_result.mappings().fetchall.return_value = val
                return mock_result
            elif idx < len(results_list) and isinstance(results_list[idx], Exception):
                val = results_list[idx]
                idx += 1
                raise val
            else:
                # Default for tests not focusing on stale workers: no stale workers
                mock_result.mappings().fetchall.return_value = []
                return mock_result

        # Check if this is the disconnected subscriber candidates query
        if "disconnect_grace_started_at" in sql and "chat_generation_runs" in sql:
            mock_result.scalars().all.return_value = []
            return mock_result

        if idx < len(results_list):
            val = results_list[idx]
            idx += 1
        else:
            val = None

        if isinstance(val, Exception):
            raise val
        if isinstance(val, list):
            mock_result.scalars().all.return_value = val
            mock_result.mappings().fetchall.return_value = val
        elif isinstance(val, dict):
            mock_result.mappings().fetchone.return_value = val
            mock_result.scalars().all.return_value = []
        else:
            mock_result.mappings().fetchone.return_value = None
            mock_result.mappings().fetchall.return_value = []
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


@pytest.mark.asyncio
async def test_poll_and_dispatch_invokes_stale_worker_recovery():
    """Case 8: Poll and dispatch discovers and recovers expired running workers."""
    stale_gen_id = uuid.uuid4()
    worker_token = uuid.uuid4()
    asst_msg_id = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"requeued_count": 0},  # requeue_expired_chat_generation_dispatches
        [{"generation_id": str(stale_gen_id), "worker_token": str(worker_token), "worker_epoch": 3}],
        {"message_id": str(asst_msg_id)},  # recover_stale_chat_generation
        [],  # get_due_queued_chat_generations
    ])

    summary = await poll_and_dispatch(session_factory=session_factory, dispatcher=AsyncMock())

    assert summary["recovered_stale"] == 1
    recover_call = next(
        c for c in session.execute.call_args_list
        if "recover_stale_chat_generation" in str(c[0][0])
    )
    params = recover_call[0][1]
    assert params["generation_id"] == str(stale_gen_id)
    assert params["worker_token"] == str(worker_token)
    assert params["worker_epoch"] == 3


@pytest.mark.asyncio
async def test_recover_stale_running_workers_expired_worker_recovered():
    """Case 9: Direct recover_stale_running_workers call recovers expired worker."""
    gen_id = uuid.uuid4()
    token = uuid.uuid4()
    msg_id = uuid.uuid4()

    session_factory, session = _make_mock_session([
        [{"generation_id": str(gen_id), "worker_token": str(token), "worker_epoch": 5}],
        {"message_id": str(msg_id)},
    ])

    count = await recover_stale_running_workers(session_factory=session_factory)
    assert count == 1


@pytest.mark.asyncio
async def test_recover_stale_running_workers_unexpired_not_recovered():
    """Case 10: When RPC returns NULL (unexpired lease or state mismatch), not counted as recovered."""
    gen_id = uuid.uuid4()
    token = uuid.uuid4()

    session_factory, session = _make_mock_session([
        [{"generation_id": str(gen_id), "worker_token": str(token), "worker_epoch": 2}],
        {"message_id": None},  # RPC returns NULL because lease is not actually expired
    ])

    count = await recover_stale_running_workers(session_factory=session_factory)
    assert count == 0


@pytest.mark.asyncio
async def test_fetch_stale_worker_candidates_bounds_limit():
    """Case 11: Candidate fetch clamps negative and excessively large limits."""
    session_factory, session = _make_mock_session([
        [],
        [],
    ])

    await fetch_stale_worker_candidates(limit=-5, session_factory=session_factory)
    args_neg = session.execute.call_args_list[0][0][1]
    assert args_neg["limit"] == 1

    await fetch_stale_worker_candidates(limit=9999, session_factory=session_factory)
    args_large = session.execute.call_args_list[1][0][1]
    assert args_large["limit"] == 100


@pytest.mark.asyncio
async def test_recover_stale_running_workers_exception_isolation():
    """Case 12: An exception during one recovery attempt does not abort the batch."""
    good_id_1, token_1 = uuid.uuid4(), uuid.uuid4()
    bad_id, token_bad = uuid.uuid4(), uuid.uuid4()
    good_id_2, token_2 = uuid.uuid4(), uuid.uuid4()
    msg_id = uuid.uuid4()

    candidates = [
        {"generation_id": str(good_id_1), "worker_token": str(token_1), "worker_epoch": 1},
        {"generation_id": str(bad_id), "worker_token": str(token_bad), "worker_epoch": 1},
        {"generation_id": str(good_id_2), "worker_token": str(token_2), "worker_epoch": 1},
    ]

    session_factory, session = _make_mock_session([
        candidates,
        {"message_id": str(msg_id)},       # good 1 succeeds
        RuntimeError("DB query timeout"),   # bad raises
        {"message_id": str(msg_id)},       # good 2 succeeds
    ])

    count = await recover_stale_running_workers(session_factory=session_factory)
    assert count == 2


@pytest.mark.asyncio
async def test_stale_worker_fencing_after_recovery():
    """Case 13: RPC invocation contract enforces epoch fencing parameters."""
    gen_id = uuid.uuid4()
    old_token = uuid.uuid4()
    old_epoch = 1

    session_factory, session = _make_mock_session([
        [{"generation_id": str(gen_id), "worker_token": str(old_token), "worker_epoch": old_epoch}],
        {"message_id": str(uuid.uuid4())},
    ])

    await recover_stale_running_workers(session_factory=session_factory)

    rpc_call = next(
        c for c in session.execute.call_args_list
        if "recover_stale_chat_generation" in str(c[0][0])
    )
    assert rpc_call[0][1]["worker_token"] == str(old_token)
    assert rpc_call[0][1]["worker_epoch"] == old_epoch


@pytest.mark.asyncio
async def test_poll_and_dispatch_recovers_both_expired_dispatches_and_stale_workers():
    """Case 14: Poller reclaims both expired dispatch leases and stale worker leases."""
    stale_gen = uuid.uuid4()
    token = uuid.uuid4()
    msg_id = uuid.uuid4()
    due_gen = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"requeued_count": 2},  # 2 expired dispatches requeued
        [{"generation_id": str(stale_gen), "worker_token": str(token), "worker_epoch": 1}],
        {"message_id": str(msg_id)},  # 1 stale running worker recovered
        [str(due_gen)],  # 1 due generation
    ])

    dispatcher_mock = AsyncMock(return_value=True)
    summary = await poll_and_dispatch(session_factory=session_factory, dispatcher=dispatcher_mock)

    assert summary["requeued_expired"] == 2
    assert summary["recovered_stale"] == 1
    assert summary["polled"] == 1
    assert summary["dispatched"] == 1


@pytest.mark.asyncio
async def test_poll_and_dispatch_repeated_runs_idempotent():
    """Case 15: Repeated poller runs on the same generation are idempotent and do not duplicate."""
    stale_gen = uuid.uuid4()
    token = uuid.uuid4()
    msg_id = uuid.uuid4()

    session_factory_1, _ = _make_mock_session([
        {"requeued_count": 0},
        [{"generation_id": str(stale_gen), "worker_token": str(token), "worker_epoch": 1}],
        {"message_id": str(msg_id)},
        [],
    ])
    session_factory_2, _ = _make_mock_session([
        {"requeued_count": 0},
        [],
        [],
    ])

    summary_1 = await poll_and_dispatch(session_factory=session_factory_1, dispatcher=AsyncMock())
    summary_2 = await poll_and_dispatch(session_factory=session_factory_2, dispatcher=AsyncMock())

    assert summary_1["recovered_stale"] == 1
    assert summary_2["recovered_stale"] == 0
