"""Unit tests for ChatGenerationDispatcher (C2.5).

Covers:
1. Successful dispatch.
2. No dispatch token returned (ineligible / already claimed).
3. Modal spawn failure (requeues via fail_chat_generation_dispatch).
4. Failure to record Modal call ID after successful spawn (soft error, still returns True).
5. Stale dispatch token handling.
6. Database RPC exception handling.
7. Duplicate dispatch invocation (idempotency).
8. Forwarding of ONLY generation_id and dispatch_token identifiers to Modal.
"""
from __future__ import annotations

import contextlib
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from sqlalchemy.exc import OperationalError

from app.services.chat_generation_dispatcher import (
    ChatGenerationDispatcher,
    dispatch_generation,
)


class _FakeModalCall:
    def __init__(self, object_id: str) -> None:
        self.object_id = object_id


def _make_mock_session(execute_results: list[Any]) -> Any:
    """Create a mock async session that yields rows from execute_results sequentially."""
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
        if isinstance(val, dict):
            mock_result.mappings().fetchone.return_value = val
        else:
            mock_result.mappings().fetchone.return_value = None
        return mock_result

    session.execute = AsyncMock(side_effect=_execute)
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    @contextlib.asynccontextmanager
    async def _session_factory():
        yield session

    return _session_factory, session


@pytest.mark.asyncio
async def test_1_successful_dispatch():
    """Case 1: Generation claimed, Modal spawned, call ID recorded successfully."""
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()
    modal_call_id = "mod-call-12345"

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},  # claim_chat_generation_dispatch
        {"recorded": True},                  # record_chat_generation_modal_call
    ])

    spawn_mock = MagicMock(return_value=_FakeModalCall(modal_call_id))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    success = await dispatcher.dispatch(gen_id)

    assert success is True
    spawn_mock.assert_called_once_with(str(gen_id), str(dispatch_token))
    assert session.execute.call_count == 2
    assert session.commit.call_count == 2


@pytest.mark.asyncio
async def test_2_no_dispatch_token_returned():
    """Case 2: When claim_chat_generation_dispatch returns NULL (ineligible or claimed), return False."""
    gen_id = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"dispatch_token": None},  # claim returns NULL
    ])

    spawn_mock = MagicMock()
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    success = await dispatcher.dispatch(gen_id)

    assert success is False
    spawn_mock.assert_not_called()
    assert session.execute.call_count == 1


@pytest.mark.asyncio
async def test_3_modal_spawn_failure():
    """Case 3: Modal spawn raises an exception -> fails dispatch via RPC and returns False."""
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},  # claim
        {"outcome": "queued"},              # fail_chat_generation_dispatch
    ])

    spawn_mock = MagicMock(side_effect=RuntimeError("Modal connection refused"))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    success = await dispatcher.dispatch(gen_id)

    assert success is False
    spawn_mock.assert_called_once_with(str(gen_id), str(dispatch_token))
    # Must have recorded the failure in database
    assert session.execute.call_count == 2
    second_call_sql = str(session.execute.call_args_list[1][0][0])
    assert "fail_chat_generation_dispatch" in second_call_sql


@pytest.mark.asyncio
async def test_4_failure_to_record_modal_call_id():
    """Case 4: Worker is spawned, but record_chat_generation_modal_call returns False (soft warning).

    Should still return True because worker process was successfully launched.
    """
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"recorded": False},  # recording returns false
    ])

    spawn_mock = MagicMock(return_value=_FakeModalCall("call-abc"))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    success = await dispatcher.dispatch(gen_id)

    assert success is True
    spawn_mock.assert_called_once()
    assert session.execute.call_count == 2


@pytest.mark.asyncio
async def test_5_stale_dispatch_token_on_failure():
    """Case 5: When spawn fails and fail_chat_generation_dispatch reports 'stale', handled cleanly."""
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"outcome": "stale"},  # lease expired while attempting spawn
    ])

    spawn_mock = MagicMock(side_effect=TimeoutError("Spawn timed out"))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    success = await dispatcher.dispatch(gen_id)

    assert success is False
    assert session.execute.call_count == 2


@pytest.mark.asyncio
async def test_6_database_rpc_exception():
    """Case 6: Database connection failure during claim propagates as exception."""
    gen_id = uuid.uuid4()

    session_factory, _ = _make_mock_session([
        OperationalError("connection closed", None, None),
    ])

    spawn_mock = MagicMock()
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    with pytest.raises(OperationalError):
        await dispatcher.dispatch(gen_id)

    spawn_mock.assert_not_called()


@pytest.mark.asyncio
async def test_7_duplicate_dispatch_invocation():
    """Case 7: Duplicate dispatch calls for same generation ID.

    First invocation succeeds; second invocation finds row already claimed (NULL token) and returns False.
    """
    gen_id = uuid.uuid4()
    token1 = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"dispatch_token": token1},  # first dispatch claims
        {"recorded": True},
        {"dispatch_token": None},    # second dispatch sees row not in 'queued' state
    ])

    spawn_mock = MagicMock(return_value=_FakeModalCall("call-first"))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    first = await dispatcher.dispatch(gen_id)
    second = await dispatcher.dispatch(gen_id)

    assert first is True
    assert second is False
    assert spawn_mock.call_count == 1


@pytest.mark.asyncio
async def test_8_forwards_only_identifiers_to_modal():
    """Case 8: Strict worker contract check: only generation_id and dispatch_token are passed.

    No prompts, secrets, tokens, or configuration payloads may be passed to Modal worker.
    """
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    session_factory, _ = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"recorded": True},
    ])

    spawn_mock = MagicMock(return_value=_FakeModalCall("call-check-args"))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    await dispatcher.dispatch(gen_id)

    assert spawn_mock.call_count == 1
    args, kwargs = spawn_mock.call_args
    assert len(args) == 2
    assert len(kwargs) == 0
    # Must be valid UUID strings
    assert uuid.UUID(args[0]) == gen_id
    assert uuid.UUID(args[1]) == dispatch_token
    assert isinstance(args[0], str)
    assert isinstance(args[1], str)


@pytest.mark.asyncio
async def test_9_dispatch_failure_retry_exhaustion_and_stale_protection():
    """Case 9: When dispatch failure reaches max attempts, RPC records terminal 'failed'.

    Verifies:
    1. Dispatcher catches spawn failure and reports failure via fail_chat_generation_dispatch.
    2. When max_attempts is reached, outcome is 'failed' and dispatch() returns False.
    3. Stale dispatch tokens cannot record modal call IDs or overwrite terminal outcome.
    """
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()
    stale_token = uuid.uuid4()

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"outcome": "failed"},
        {"recorded": False},
        {"outcome": "stale"},
    ])

    spawn_mock = MagicMock(side_effect=RuntimeError("Modal capacity exhausted"))
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=spawn_mock,
    )

    success = await dispatcher.dispatch(gen_id)

    assert success is False
    assert spawn_mock.call_count == 1

    fail_call = session.execute.call_args_list[1]
    fail_sql = str(fail_call[0][0])
    fail_params = fail_call[0][1]
    assert "fail_chat_generation_dispatch" in fail_sql
    assert fail_params["generation_id"] == str(gen_id)
    assert fail_params["dispatch_token"] == str(dispatch_token)
    assert fail_params["max_attempts"] == 5

    recorded = await dispatcher._record_modal_call(gen_id, stale_token, "late-modal-id")
    assert recorded is False

    stale_outcome = await dispatcher._fail_dispatch(gen_id, stale_token, "late failure")
    assert stale_outcome == "stale"


@pytest.mark.asyncio
async def test_10_modal_function_lookup_uses_deployed_app_and_records_call_id(monkeypatch):
    """C2.40: Default spawner resolves modal.Function.from_name without importing deploy.modal_app."""
    import sys
    from types import SimpleNamespace

    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()
    modal_call_id = "fc-modal-deployed-123"

    fake_spawn = MagicMock(return_value=_FakeModalCall(modal_call_id))
    fake_from_name = MagicMock(return_value=SimpleNamespace(spawn=fake_spawn))
    fake_modal = SimpleNamespace(Function=SimpleNamespace(from_name=fake_from_name))

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    # Block deploy.modal_app to prove runtime dispatch never imports the deploy entrypoint.
    monkeypatch.setitem(sys.modules, "deploy", None)
    monkeypatch.setitem(sys.modules, "deploy.modal_app", None)

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"recorded": True},
    ])

    dispatcher = ChatGenerationDispatcher(session_factory=session_factory)
    success = await dispatcher.dispatch(gen_id)

    assert success is True
    fake_from_name.assert_called_once_with("ai-tutor-api", "process_chat_generation")
    fake_spawn.assert_called_once_with(str(gen_id), str(dispatch_token))
    assert session.execute.call_count == 2
    record_call = session.execute.call_args_list[1]
    assert "record_chat_generation_modal_call" in str(record_call[0][0])
    assert record_call[0][1]["modal_call_id"] == modal_call_id


@pytest.mark.asyncio
async def test_11_modal_function_lookup_failure_invokes_fail_dispatch(monkeypatch):
    """C2.40: Failure during modal.Function.from_name lookup invokes fail_chat_generation_dispatch."""
    import sys
    from types import SimpleNamespace

    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    fake_from_name = MagicMock(side_effect=RuntimeError("Modal app ai-tutor-api not found"))
    fake_modal = SimpleNamespace(Function=SimpleNamespace(from_name=fake_from_name))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"outcome": "queued"},
    ])

    dispatcher = ChatGenerationDispatcher(session_factory=session_factory)
    success = await dispatcher.dispatch(gen_id)

    assert success is False
    fake_from_name.assert_called_once_with("ai-tutor-api", "process_chat_generation")
    assert session.execute.call_count == 2
    fail_call = session.execute.call_args_list[1]
    assert "fail_chat_generation_dispatch" in str(fail_call[0][0])
    assert fail_call[0][1]["generation_id"] == str(gen_id)
    assert fail_call[0][1]["dispatch_token"] == str(dispatch_token)
    assert "not found" in fail_call[0][1]["error"]


@pytest.mark.asyncio
async def test_12_modal_lookup_spawn_failure_invokes_fail_dispatch(monkeypatch):
    """C2.40: Failure during modal.Function.from_name(...).spawn() invokes fail_chat_generation_dispatch."""
    import sys
    from types import SimpleNamespace

    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    fake_spawn = MagicMock(side_effect=RuntimeError("Modal remote hydration failed"))
    fake_from_name = MagicMock(return_value=SimpleNamespace(spawn=fake_spawn))
    fake_modal = SimpleNamespace(Function=SimpleNamespace(from_name=fake_from_name))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    session_factory, session = _make_mock_session([
        {"dispatch_token": dispatch_token},
        {"outcome": "queued"},
    ])

    dispatcher = ChatGenerationDispatcher(session_factory=session_factory)
    success = await dispatcher.dispatch(gen_id)

    assert success is False
    fake_from_name.assert_called_once_with("ai-tutor-api", "process_chat_generation")
    fake_spawn.assert_called_once_with(str(gen_id), str(dispatch_token))
    assert session.execute.call_count == 2
    fail_call = session.execute.call_args_list[1]
    assert "fail_chat_generation_dispatch" in str(fail_call[0][0])
    assert fail_call[0][1]["generation_id"] == str(gen_id)
    assert fail_call[0][1]["dispatch_token"] == str(dispatch_token)
    assert "hydration failed" in fail_call[0][1]["error"]
