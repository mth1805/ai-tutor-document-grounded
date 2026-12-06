"""C2 Production Readiness verification suite (Blockers A, B, C & lifecycle hardening).

Covers:
1. Blocker A: Every assistant write path sets a valid non-NULL generation_status
   and rejects NULL/unsupported statuses; Expand-Contract rollout SQL compatibility
   with legacy Modal v15 NULL-status writes followed by backfill and strict Contract.
2. Blocker B / Migration hardening: 20261127120000 grants service_role EXECUTE on
   request_chat_generation_cancel, upsert_chat_generation_subscriber, and
   release_chat_generation_subscriber while keeping PUBLIC/anon revoked and
   preserving auth.uid() ownership enforcement.
3. Blocker C: Modal C2 worker registration, warm-container asyncio.Runner loop
   reuse in poll_chat_generation_queue, dispatcher environment_name forwarding,
   async .aio non-blocking spawn, and bounded spawn timeout -> fail_dispatch.
4. API & SSE hardening: 409 Conflict mapping for PZ001 (ACTIVE_GENERATION_EXISTS)
   and 40001 (STALE_CONVERSATION_CONTEXT), 422 for SnapshotPreparationError,
   404 for cancel 42501 race, verified_user binding in stream_generation_lifecycle,
   and disconnect reconciliation in chat_generation_queue.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sqlparse
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.security import AuthenticatedUser, get_current_user
from app.db.session import get_db
from app.main import app
from app.schemas.message import MessageCreate
from app.services.chat_generation_context import PreparedSnapshot, SnapshotPreparationError
from app.services.chat_generation_dispatcher import ChatGenerationDispatcher
from app.services.chat_generation_sse import stream_generation_lifecycle
from app.services.conversation_service import (
    ConversationService,
    _IN_MEMORY_CONVERSATIONS,
    _IN_MEMORY_MESSAGES,
)
from app.workers.chat_generation_queue import (
    reconcile_disconnected_generations,
)
from tests.test_rls_context import _validate_rls_test_target


TEST_USER_ID = uuid.UUID("aaaaaaaa-1111-4111-8111-111111111111")
TEST_CONV_ID = uuid.UUID("bbbbbbbb-2222-4222-8222-222222222222")
TEST_WS_ID = uuid.UUID("cccccccc-3333-4333-8333-333333333333")
TEST_GEN_ID = uuid.UUID("dddddddd-4444-4444-8444-444444444444")
TEST_USER = AuthenticatedUser(id=TEST_USER_ID, email="prod-audit@example.com")


class _FakeOrigError(Exception):
    def __init__(self, sqlstate: str, message: str = ""):
        super().__init__(message or sqlstate)
        self.sqlstate = sqlstate


def _make_dbapi_error(sqlstate: str, message: str = "") -> DBAPIError:
    return DBAPIError("SELECT 1", {}, _FakeOrigError(sqlstate, message))


def _mock_conversation(version: int = 1):
    conv = MagicMock()
    conv.id = TEST_CONV_ID
    conv.user_id = TEST_USER_ID
    conv.workspace_id = TEST_WS_ID
    conv.conversation_version = version
    return conv


@pytest.fixture
def override_auth_and_db():
    mock_session = AsyncMock()
    app.dependency_overrides[get_current_user] = lambda: TEST_USER
    app.dependency_overrides[get_db] = lambda: mock_session
    yield mock_session
    app.dependency_overrides.pop(get_current_user, None)
    app.dependency_overrides.pop(get_db, None)


# ---------------------------------------------------------------------------
# 1. Blocker A: Assistant write-path validation & status enforcement
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("bad_status", [None, "", "pending", "cancelled", "running", "unknown"])
async def test_assistant_write_paths_reject_null_or_invalid_generation_status(bad_status):
    """No assistant message write helper may accept NULL or invalid generation_status."""
    with pytest.raises(ValueError, match="supported generation_status"):
        await ConversationService.create_message(
            db=None,
            conversation_id=TEST_CONV_ID,
            user_id=TEST_USER_ID,
            data=MessageCreate(role="assistant", content="answer"),
            generation_status=bad_status,
        )

    with pytest.raises(ValueError, match="supported generation_status"):
        await ConversationService.create_message_pair(
            db=None,
            conversation_id=TEST_CONV_ID,
            user_id=TEST_USER_ID,
            user_data=MessageCreate(role="user", content="question"),
            assistant_data=MessageCreate(role="assistant", content="answer"),
            assistant_generation_status=bad_status,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="supported generation_status"):
        await ConversationService.create_direct_reply_message_pair(
            service_db=None,
            conversation_id=TEST_CONV_ID,
            current_user=TEST_USER,
            user_data=MessageCreate(role="user", content="question"),
            assistant_data=MessageCreate(role="assistant", content="answer"),
            assistant_generation_status=bad_status,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_message_pair_helpers_reject_swapped_roles():
    """Message pair helpers enforce exact user + assistant roles."""
    with pytest.raises(ValueError, match="role='user'"):
        await ConversationService.create_message_pair(
            db=None,
            conversation_id=TEST_CONV_ID,
            user_id=TEST_USER_ID,
            user_data=MessageCreate(role="assistant", content="wrong"),
            assistant_data=MessageCreate(role="assistant", content="answer"),
            assistant_generation_status="completed",
        )

    with pytest.raises(ValueError, match="role='assistant'"):
        await ConversationService.create_direct_reply_message_pair(
            service_db=None,
            conversation_id=TEST_CONV_ID,
            current_user=TEST_USER,
            user_data=MessageCreate(role="user", content="question"),
            assistant_data=MessageCreate(role="user", content="wrong"),
            assistant_generation_status="completed",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "valid_status",
    ["completed", "incomplete", "interrupted", "blocked", "failed", "unverified"],
)
async def test_assistant_write_paths_accept_every_supported_status(valid_status):
    """Every valid C2 status is preserved verbatim without coercion."""
    from datetime import datetime, timezone
    from app.models.conversation import Conversation

    conv = Conversation(
        id=TEST_CONV_ID,
        workspace_id=TEST_WS_ID,
        user_id=TEST_USER_ID,
        title="Audit Conv",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    _IN_MEMORY_CONVERSATIONS[TEST_CONV_ID] = conv
    try:
        user_msg, asst_msg = await ConversationService.create_direct_reply_message_pair(
            service_db=None,
            conversation_id=TEST_CONV_ID,
            current_user=TEST_USER,
            user_data=MessageCreate(role="user", content="question"),
            assistant_data=MessageCreate(role="assistant", content="reply"),
            assistant_generation_status=valid_status,
            assistant_generation_metadata={"reason": "test"},
        )
        assert user_msg.role == "user"
        assert user_msg.generation_status is None
        assert user_msg.generation_metadata is None
        assert asst_msg.role == "assistant"
        assert asst_msg.generation_status == valid_status
        assert asst_msg.generation_metadata == {"reason": "test"}
    finally:
        _IN_MEMORY_CONVERSATIONS.pop(TEST_CONV_ID, None)
        _IN_MEMORY_MESSAGES.clear()


# ---------------------------------------------------------------------------
# 2. API Conflict / Error Mapping & Background Dispatch Isolation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sqlstate,message,expected_status",
    [
        ("PZ001", "ACTIVE_GENERATION_EXISTS", 409),
        ("40001", "STALE_CONVERSATION_CONTEXT", 409),
        ("23505", "duplicate key value", 409),
        ("42501", "conversation not found or unauthorized", 404),
        ("42501", "workspace not found or unauthorized", 404),
        ("42501", "selected document not found or unauthorized", 404),
        ("42501", "snapshot evidence is not an authorized stored chunk", 404),
        ("42501", "permission denied for table messages", 500),
        ("42501", "permission denied for function create_chat_generation_with_snapshot", 500),
    ],
)
async def test_stream_chat_maps_snapshot_acceptance_db_errors_cleanly(
    override_auth_and_db, sqlstate, message, expected_status
):
    """Acceptance race/auth errors map to 409/404; unexpected DB ACL 42501 maps to 500."""
    with patch("app.services.conversation_service.ConversationService.get_conversation", AsyncMock(return_value=_mock_conversation())), \
         patch("app.api.v1.chat.prepare_generation_context", AsyncMock(return_value={
             "type": "snapshot",
             "prepared": MagicMock(spec=PreparedSnapshot),
             "normalized_mode": "Detailed Guidance",
             "fingerprint": "a" * 64,
             "selected_document_ids": [],
         })), \
         patch("app.api.v1.chat.service_role_session") as mock_srs, \
         patch("app.api.v1.chat.accept_generation_snapshot", AsyncMock(side_effect=_make_dbapi_error(sqlstate, message))):
        mock_srs.return_value.__aenter__.return_value = AsyncMock()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Concurrent question"},
            )
            assert resp.status_code == expected_status
            if expected_status == 500:
                assert "permission denied" not in resp.text.lower()
                assert "messages" not in resp.text.lower()


@pytest.mark.asyncio
async def test_stream_chat_db_permission_42501_logs_structured_diagnostics_without_secrets(
    override_auth_and_db, caplog
):
    """Unexpected PostgreSQL 42501 logs safe structured diagnostics and never leaks DB internals or message content."""
    import logging

    secret_query = "TOP_SECRET_USER_QUESTION_PAYLOAD_12345"
    prepared_mock = MagicMock(spec=PreparedSnapshot)
    prepared_mock.payload = {"generation_path": "document", "evidence": [{"chunk_id": "c1"}]}

    with caplog.at_level(logging.WARNING, logger="app.api.v1.chat"), \
         patch("app.services.conversation_service.ConversationService.get_conversation", AsyncMock(return_value=_mock_conversation())), \
         patch("app.api.v1.chat.prepare_generation_context", AsyncMock(return_value={
             "type": "snapshot",
             "prepared": prepared_mock,
             "normalized_mode": "Detailed Guidance",
             "fingerprint": "a" * 64,
             "selected_document_ids": [],
         })), \
         patch("app.api.v1.chat.service_role_session") as mock_srs, \
         patch(
             "app.api.v1.chat.accept_generation_snapshot",
             AsyncMock(side_effect=_make_dbapi_error("42501", "permission denied for table messages")),
         ):
        mock_srs.return_value.__aenter__.return_value = AsyncMock()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": secret_query},
            )

    assert resp.status_code == 500
    assert "permission denied" not in resp.text.lower()
    assert "messages" not in resp.text.lower()
    error_logs = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert any("chat_snapshot_acceptance_db_permission_error" in msg for msg in error_logs)
    assert any("sqlstate=42501" in msg and "stage=accept_generation_snapshot" in msg for msg in error_logs)
    assert any("exception_class=_FakeOrigError" in msg for msg in error_logs)
    assert all(secret_query not in msg for msg in error_logs)


@pytest.mark.asyncio
async def test_stream_chat_maps_snapshot_preparation_error_to_422(override_auth_and_db):
    with patch("app.services.conversation_service.ConversationService.get_conversation", AsyncMock(return_value=_mock_conversation())), \
         patch("app.api.v1.chat.prepare_generation_context", AsyncMock(return_value={
             "type": "snapshot",
             "prepared": MagicMock(spec=PreparedSnapshot),
             "normalized_mode": "Detailed Guidance",
             "fingerprint": "a" * 64,
             "selected_document_ids": [],
         })), \
         patch("app.api.v1.chat.service_role_session") as mock_srs, \
         patch("app.api.v1.chat.accept_generation_snapshot", AsyncMock(side_effect=SnapshotPreparationError("Snapshot too large"))):
        mock_srs.return_value.__aenter__.return_value = AsyncMock()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Huge request"},
            )
            assert resp.status_code == 422
            assert "Snapshot too large" in resp.text


@pytest.mark.asyncio
async def test_cancel_endpoint_maps_42501_race_to_404(override_auth_and_db):
    with patch("app.services.conversation_service.ConversationService.get_conversation", AsyncMock(return_value=_mock_conversation())), \
         patch("app.api.v1.chat.service_role_session") as mock_srs:
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db
        res_owner = MagicMock()
        res_owner.mappings().fetchone.return_value = {
            "generation_id": TEST_GEN_ID,
            "conversation_id": TEST_CONV_ID,
            "user_id": TEST_USER_ID,
            "state": "running",
        }
        fake_db.execute.side_effect = [res_owner, MagicMock(), _make_dbapi_error("42501", "generation not found")]
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 404
            fake_db.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_endpoint_maps_42501_db_permission_error_to_500(override_auth_and_db):
    with patch("app.services.conversation_service.ConversationService.get_conversation", AsyncMock(return_value=_mock_conversation())), \
         patch("app.api.v1.chat.service_role_session") as mock_srs:
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db
        res_owner = MagicMock()
        res_owner.mappings().fetchone.return_value = {
            "generation_id": TEST_GEN_ID,
            "conversation_id": TEST_CONV_ID,
            "user_id": TEST_USER_ID,
            "state": "running",
        }
        fake_db.execute.side_effect = [
            res_owner,
            MagicMock(),
            _make_dbapi_error("42501", "permission denied for table messages"),
        ]
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 500
            assert "permission denied" not in resp.text.lower()
            fake_db.rollback.assert_awaited_once()


# ---------------------------------------------------------------------------
# 3. SSE Subscriber Session Binding (Root cause fix for auth.uid() = NULL)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sse_stream_binds_verified_user_when_using_default_service_role_session(monkeypatch):
    """stream_generation_lifecycle MUST pass verified_user so auth.uid() succeeds in subscriber RPCs."""
    from app.services import chat_generation_sse as sse_module

    captured_users: list[AuthenticatedUser | None] = []
    statements: list[str] = []

    @contextlib.asynccontextmanager
    async def fake_service_role_session(*, verified_user: AuthenticatedUser | None = None):
        captured_users.append(verified_user)
        db = AsyncMock()

        async def _exec(stmt, params=None):
            sql = str(stmt)
            statements.append(sql)
            res = MagicMock()
            if "FROM public.chat_generation_runs" in sql:
                res.mappings().fetchone.return_value = {
                    "state": "completed",
                    "assistant_message_id": None,
                    "cancel_reason": None,
                }
            else:
                res.mappings().fetchone.return_value = None
            return res

        db.execute.side_effect = _exec
        yield db

    monkeypatch.setattr(sse_module, "service_role_session", fake_service_role_session)

    events = [
        ev async for ev in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id=TEST_USER_ID,
            poll_interval=0.005,
        )
    ]

    assert len(events) >= 2
    assert any("upsert_chat_generation_subscriber" in s for s in statements)
    assert any("release_chat_generation_subscriber" in s for s in statements)
    assert len(captured_users) >= 3
    assert all(u is not None and u.id == TEST_USER_ID for u in captured_users)


# ---------------------------------------------------------------------------
# 4. Blocker C: Dispatcher environment, async .aio spawn, timeout & Modal app
# ---------------------------------------------------------------------------

def _make_dispatcher_session(results: list[object]):
    session = AsyncMock()
    it = iter(results)

    async def _exec(stmt, params=None):
        val = next(it, None)
        res = MagicMock()
        res.mappings().fetchone.return_value = val
        return res

    session.execute = AsyncMock(side_effect=_exec)
    session.commit = AsyncMock()

    @contextlib.asynccontextmanager
    async def factory():
        yield session

    return factory, session


@pytest.mark.asyncio
async def test_dispatcher_passes_explicit_modal_environment_and_uses_async_aio(monkeypatch):
    """Dispatcher forwards environment_name when configured and awaits spawn.aio."""
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()
    spawn_args: list[tuple[str, str]] = []

    async def fake_aio_spawn(g: str, d: str):
        spawn_args.append((g, d))
        return SimpleNamespace(object_id="fc-async-prod-1")

    sync_spawn = MagicMock(side_effect=AssertionError("sync spawn must not block when .aio coroutine exists"))
    sync_spawn.aio = fake_aio_spawn
    fake_from_name = MagicMock(return_value=SimpleNamespace(spawn=sync_spawn))
    fake_modal = SimpleNamespace(Function=SimpleNamespace(from_name=fake_from_name))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    session_factory, session = _make_dispatcher_session([
        {"dispatch_token": dispatch_token},
        {"recorded": True},
    ])
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_environment="production",
    )

    ok = await dispatcher.dispatch(gen_id)

    assert ok is True
    fake_from_name.assert_called_once_with(
        "ai-tutor-api",
        "process_chat_generation",
        environment_name="production",
    )
    assert spawn_args == [(str(gen_id), str(dispatch_token))]
    assert session.execute.call_count == 2


@pytest.mark.asyncio
async def test_dispatcher_handles_spawn_timeout_and_requeues():
    """A hanging async Modal spawn times out cleanly and invokes fail_chat_generation_dispatch."""
    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()

    async def hanging_spawner(_g: str, _d: str):
        await asyncio.sleep(10)

    session_factory, session = _make_dispatcher_session([
        {"dispatch_token": dispatch_token},
        {"outcome": "queued"},
    ])
    dispatcher = ChatGenerationDispatcher(
        session_factory=session_factory,
        modal_spawner=hanging_spawner,
        spawn_timeout_seconds=1.0,
    )
    # Override directly to keep test fast without violating constructor floor
    dispatcher._spawn_timeout_seconds = 0.05

    ok = await dispatcher.dispatch(gen_id)

    assert ok is False
    assert session.execute.call_count == 2
    fail_sql = str(session.execute.call_args_list[1][0][0])
    fail_params = session.execute.call_args_list[1][0][1]
    assert "fail_chat_generation_dispatch" in fail_sql
    assert "timed out" in fail_params["error"]


@pytest.mark.filterwarnings("ignore:.*function is executing locally.*:UserWarning")
def test_modal_app_registers_c2_workers_and_reuses_poller_event_loop(monkeypatch):
    """Modal app defines both C2 functions on CPU and reuses a persistent Runner loop in poller."""
    pytest.importorskip("modal")
    import deploy.modal_app as modal_app

    assert repr(modal_app.process_chat_generation) == "Function(process_chat_generation)"
    assert repr(modal_app.poll_chat_generation_queue) == "Function(poll_chat_generation_queue)"
    assert modal_app.process_chat_generation._spec_.gpus is None
    assert modal_app.poll_chat_generation_queue._spec_.gpus is None

    # Verify poll_chat_generation_queue reuses the SAME event loop across consecutive calls
    observed_loops: list[asyncio.AbstractEventLoop] = []

    async def fake_poll_and_dispatch(limit: int = 10):
        observed_loops.append(asyncio.get_running_loop())
        return {"polled": 0, "dispatched": 0}

    monkeypatch.setattr("app.workers.chat_generation_queue.poll_and_dispatch", fake_poll_and_dispatch)
    try:
        modal_app.poll_chat_generation_queue.local()
        modal_app.poll_chat_generation_queue.local()
    finally:
        runner = getattr(modal_app, "_chat_poll_runner", None)
        if runner is not None:
            runner.close()
            delattr(modal_app, "_chat_poll_runner")

    assert len(observed_loops) == 2
    assert observed_loops[0] is observed_loops[1]


# ---------------------------------------------------------------------------
# 5. Disconnect Reconciliation in Chat Generation Queue Poller
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reconcile_disconnected_generations_calls_rpc_and_isolates_errors():
    gen_ok = uuid.uuid4()
    gen_err = uuid.uuid4()
    gen_grace = uuid.uuid4()

    session = AsyncMock()
    calls: list[tuple[str, dict]] = []

    async def _exec(stmt, params=None):
        sql = str(stmt)
        calls.append((sql, dict(params or {})))
        res = MagicMock()
        if "disconnect_grace_started_at" in sql:
            res.scalars().all.return_value = [str(gen_ok), str(gen_err), str(gen_grace)]
        elif "reconcile_chat_generation_disconnect" in sql:
            gid = (params or {}).get("generation_id")
            if gid == str(gen_err):
                raise RuntimeError("transient db error")
            res.mappings().fetchone.return_value = {
                "outcome": "cancel_requested" if gid == str(gen_ok) else "subscribed"
            }
        return res

    session.execute = AsyncMock(side_effect=_exec)
    session.commit = AsyncMock()

    @contextlib.asynccontextmanager
    async def factory():
        yield session

    reconciled = await reconcile_disconnected_generations(session_factory=factory)

    assert reconciled == 1
    rpc_ids = [p["generation_id"] for sql, p in calls if "reconcile_chat_generation_disconnect" in sql]
    assert rpc_ids == [str(gen_ok), str(gen_err), str(gen_grace)]


# ---------------------------------------------------------------------------
# 6. Expand-Contract Compatibility & Service-Role RPC Grants (Live Disposable PG)
# ---------------------------------------------------------------------------

def test_20261127120000_migration_grants_service_role_and_keeps_anon_revoked():
    """Static verification of the production RPC grant hardening migration."""
    migration_path = (
        Path(__file__).resolve().parents[2]
        / "supabase"
        / "migrations"
        / "20261127120000_harden_c2_production_rpc_grants.sql"
    )
    sql = migration_path.read_text(encoding="utf-8")
    for fn in (
        "public.request_chat_generation_cancel(UUID)",
        "public.upsert_chat_generation_subscriber(UUID, UUID, INTEGER)",
        "public.release_chat_generation_subscriber(UUID, UUID)",
    ):
        assert f"REVOKE ALL ON FUNCTION {fn} FROM PUBLIC, anon;" in sql
        assert f"GRANT EXECUTE ON FUNCTION {fn} TO authenticated, service_role;" in sql


@pytest.mark.asyncio
async def test_expand_contract_rollout_compat_with_modal_v15_and_service_role_rpcs():
    """Live disposable PostgreSQL proof of Expand -> v15 write -> v16 write -> Contract."""
    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run live Expand-Contract integration test")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_expand_contract_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as conn:
            await conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            await conn.exec_driver_sql(f'''CREATE TABLE "{schema}".messages (
                id uuid PRIMARY KEY,
                role varchar(32) NOT NULL CHECK (role IN ('user','assistant','system')),
                content text NOT NULL
            )''')
            # Historical pre-C2 assistant row
            await conn.execute(text(f'''INSERT INTO "{schema}".messages (id, role, content)
                VALUES (:id, 'assistant', 'historical answer')'''), {"id": uuid.uuid4()})

            # Phase 1: EXPAND (allows legacy Modal v15 NULL generation_status writes)
            await conn.exec_driver_sql(f'''
                ALTER TABLE "{schema}".messages
                    ADD COLUMN IF NOT EXISTS generation_status VARCHAR(16),
                    ADD COLUMN IF NOT EXISTS generation_metadata JSONB
            ''')
            await conn.exec_driver_sql(f'''
                UPDATE "{schema}".messages
                   SET generation_status = 'completed'
                 WHERE role = 'assistant' AND generation_status IS NULL
            ''')
            await conn.exec_driver_sql(f'''
                ALTER TABLE "{schema}".messages
                    ADD CONSTRAINT messages_generation_status_check CHECK (
                        (role = 'assistant' AND (generation_status IS NULL OR generation_status IN (
                            'completed', 'incomplete', 'interrupted', 'blocked', 'failed', 'unverified'
                        )))
                        OR (role <> 'assistant' AND generation_status IS NULL)
                    )
            ''')

            # Modal v15 legacy write (omits generation_status -> NULL) MUST SUCCEED during Expand
            v15_msg_id = uuid.uuid4()
            await conn.execute(text(f'''INSERT INTO "{schema}".messages (id, role, content)
                VALUES (:id, 'assistant', 'written by live Modal v15 during rollout')'''), {"id": v15_msg_id})

            # Modal v16 write (explicit status) MUST SUCCEED
            await conn.execute(text(f'''INSERT INTO "{schema}".messages (id, role, content, generation_status)
                VALUES (:id, 'assistant', 'written by Modal v16', 'incomplete')'''), {"id": uuid.uuid4()})

            # Invalid status MUST STILL BE REJECTED even during Expand
            with pytest.raises(IntegrityError):
                async with conn.begin_nested():
                    await conn.execute(text(f'''INSERT INTO "{schema}".messages (id, role, content, generation_status)
                        VALUES (:id, 'assistant', 'bad', 'bogus')'''), {"id": uuid.uuid4()})

            # Phase 3: CONTRACT (runs full 20261120120000 after v15 drains)
            contract_sql = (
                migration_dir / "20261120120000_add_message_generation_metadata.sql"
            ).read_text(encoding="utf-8").replace("public.messages", f'"{schema}".messages')
            for stmt in sqlparse.split(contract_sql):
                if stmt.strip():
                    await conn.exec_driver_sql(stmt)

            # Backfilled v15 row now has generation_status = 'completed'
            status_val = await conn.scalar(text(
                f'SELECT generation_status FROM "{schema}".messages WHERE id = :id'
            ), {"id": v15_msg_id})
            assert status_val == "completed"

            # Strict Contract now REJECTS any NULL assistant status
            with pytest.raises(IntegrityError):
                async with conn.begin_nested():
                    await conn.execute(text(f'''INSERT INTO "{schema}".messages (id, role, content)
                        VALUES (:id, 'assistant', 'must fail after contract')'''), {"id": uuid.uuid4()})
    finally:
        async with engine.begin() as conn:
            await conn.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await engine.dispose()


@pytest.mark.asyncio
async def test_service_role_can_execute_cancel_and_subscriber_rpcs_with_verified_subject():
    """Live disposable PG proof that 20261127120000 unblocks service_role cancel/SSE RPCs safely."""
    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run live service_role RPC grant test")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    from tests.test_chat_generation_migration import (
        _as_role,
        _create_generation,
        _install_worker_integration_schema,
        _insert_conversation,
    )

    schema = f"codex_sr_grants_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url)
    owner = uuid.uuid4()
    intruder = uuid.uuid4()
    conv_id = uuid.uuid4()
    gen_id = uuid.uuid4()
    sub_id = uuid.uuid4()
    try:
        async with engine.begin() as conn:
            await conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            await _install_worker_integration_schema(conn, schema, migration_dir)
            await _insert_conversation(conn, schema, conv_id, owner)

        async with engine.begin() as conn:
            await _as_role(conn, "authenticated", owner)
            await _create_generation(conn, schema, generation_id=gen_id, conversation_id=conv_id, user_id=owner)

        # service_role WITH verified owner subject succeeds on upsert/release/cancel
        async with engine.begin() as conn:
            await _as_role(conn, "service_role", owner)
            assert await conn.scalar(text(
                f'SELECT "{schema}".upsert_chat_generation_subscriber(:gid, :sid, 30)'
            ), {"gid": gen_id, "sid": sub_id}) is True
            assert await conn.scalar(text(
                f'SELECT "{schema}".release_chat_generation_subscriber(:gid, :sid)'
            ), {"gid": gen_id, "sid": sub_id}) is True

        # service_role WITHOUT verified subject or with intruder subject MUST fail ownership check
        async with engine.begin() as conn:
            await _as_role(conn, "service_role", None)
            assert await conn.scalar(text(
                f'SELECT "{schema}".upsert_chat_generation_subscriber(:gid, :sid, 30)'
            ), {"gid": gen_id, "sid": sub_id}) is False
            await _as_role(conn, "service_role", intruder)
            with pytest.raises(DBAPIError) as denied:
                async with conn.begin_nested():
                    await conn.execute(text(
                        f'SELECT * FROM "{schema}".request_chat_generation_cancel(:gid)'
                    ), {"gid": gen_id})
            assert denied.value.orig.sqlstate == "42501"

        # service_role WITH verified owner subject cancels queued generation cleanly
        async with engine.begin() as conn:
            await _as_role(conn, "service_role", owner)
            row = (await conn.execute(text(
                f'SELECT * FROM "{schema}".request_chat_generation_cancel(:gid)'
            ), {"gid": gen_id})).mappings().one()
            assert row["state"] == "interrupted"
            assert row["assistant_message_id"] is not None
    finally:
        async with engine.begin() as conn:
            await conn.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await engine.dispose()


# ---------------------------------------------------------------------------
# 7. Gate F1 Remediation 1: Authenticated SSE Terminal Message Fetch & ACL
# ---------------------------------------------------------------------------

def _parse_sse_events(raw_events: list[str]) -> list[tuple[str, dict]]:
    parsed: list[tuple[str, dict]] = []
    for raw in raw_events:
        lines = [line for line in raw.strip().splitlines() if line]
        event_name = lines[0].removeprefix("event: ").strip()
        payload = json.loads(lines[1].removeprefix("data: ").strip())
        parsed.append((event_name, payload))
    return parsed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_state,expected_content,expected_meta",
    [
        (
            "completed",
            "Grounded answer [Doc: lecture.pdf, p. 4].",
            {"finish_reason": "STOP", "model_version": "gemini-3.5-flash-lite"},
        ),
        (
            "incomplete",
            "Partial answer retained [Doc: lecture.pdf, p. 4].",
            {"finish_reason": "MAX_TOKENS", "model_version": "gemini-3.5-flash-lite"},
        ),
        (
            "interrupted",
            "Interrupted partial answer [Doc: lecture.pdf, p. 4].",
            {"error_type": "LLMTimeoutError"},
        ),
    ],
)
async def test_sse_terminal_message_fetch_uses_authenticated_session_bound_to_owner(
    monkeypatch, terminal_state, expected_content, expected_meta
):
    """Terminal public.messages read for completed/incomplete/interrupted MUST use authenticated_user_session."""
    from app.services import chat_generation_sse as sse_module

    asst_msg_id = uuid.uuid4()
    service_users: list[AuthenticatedUser | None] = []
    auth_users: list[AuthenticatedUser | None] = []
    service_sqls: list[str] = []
    auth_sqls: list[str] = []

    @contextlib.asynccontextmanager
    async def fake_service_role_session(*, verified_user: AuthenticatedUser | None = None):
        service_users.append(verified_user)
        db = AsyncMock()

        async def _exec(stmt, params=None):
            sql = str(stmt)
            service_sqls.append(sql)
            if "FROM public.messages" in sql:
                raise AssertionError("service_role_session must never query public.messages directly")
            res = MagicMock()
            if "FROM public.chat_generation_runs" in sql:
                res.mappings().fetchone.return_value = {
                    "state": terminal_state,
                    "assistant_message_id": asst_msg_id,
                    "cancel_reason": "user_requested" if terminal_state == "interrupted" else None,
                    "conversation_id": TEST_CONV_ID,
                    "user_id": TEST_USER_ID,
                }
            else:
                res.mappings().fetchone.return_value = None
            return res

        db.execute.side_effect = _exec
        yield db

    @contextlib.asynccontextmanager
    async def fake_authenticated_user_session(*, verified_user: AuthenticatedUser):
        auth_users.append(verified_user)
        db = AsyncMock()

        async def _exec(stmt, params=None):
            sql = str(stmt)
            auth_sqls.append(sql)
            res = MagicMock()
            if "FROM public.messages" in sql:
                assert params == {"msg_id": str(asst_msg_id), "conversation_id": str(TEST_CONV_ID)}
                res.mappings().fetchone.return_value = {
                    "id": asst_msg_id,
                    "content": expected_content,
                    "citations": [{"source_index": 1, "document_name": "lecture.pdf", "page_start": 4, "page_end": 4}],
                    "generation_status": terminal_state,
                    "generation_metadata": expected_meta,
                }
            else:
                res.mappings().fetchone.return_value = None
            return res

        db.execute.side_effect = _exec
        yield db

    monkeypatch.setattr(sse_module, "service_role_session", fake_service_role_session)
    monkeypatch.setattr(sse_module, "authenticated_user_session", fake_authenticated_user_session)

    events = [
        ev async for ev in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id=TEST_USER_ID,
            poll_interval=0.005,
        )
    ]

    parsed = _parse_sse_events(events)
    assert [name for name, _ in parsed] == ["accepted", terminal_state]
    terminal = parsed[-1][1]
    assert terminal["status"] == terminal_state
    assert terminal["generation_status"] == terminal_state
    assert terminal["message_id"] == str(asst_msg_id)
    assert terminal["content"] == expected_content
    assert terminal["citations"] == [{"source_index": 1, "document_name": "lecture.pdf", "page_start": 4, "page_end": 4}]
    assert terminal["generation_metadata"] == expected_meta
    assert len(auth_users) == 1
    assert auth_users[0] is not None and auth_users[0].id == TEST_USER_ID
    assert any("FROM public.messages" in sql for sql in auth_sqls)
    assert not any("FROM public.messages" in sql for sql in service_sqls)
    assert all(u is not None and u.id == TEST_USER_ID for u in service_users)


@pytest.mark.asyncio
async def test_sse_terminal_message_permission_error_emits_failed_not_empty_completed(monkeypatch):
    """A 42501 permission error reading public.messages must NEVER emit an empty completed event."""
    from app.services import chat_generation_sse as sse_module

    asst_msg_id = uuid.uuid4()

    @contextlib.asynccontextmanager
    async def fake_service_role_session(*, verified_user: AuthenticatedUser | None = None):
        db = AsyncMock()

        async def _exec(stmt, params=None):
            sql = str(stmt)
            res = MagicMock()
            if "FROM public.chat_generation_runs" in sql:
                res.mappings().fetchone.return_value = {
                    "state": "completed",
                    "assistant_message_id": asst_msg_id,
                    "cancel_reason": None,
                    "conversation_id": TEST_CONV_ID,
                    "user_id": TEST_USER_ID,
                }
            else:
                res.mappings().fetchone.return_value = None
            return res

        db.execute.side_effect = _exec
        yield db

    @contextlib.asynccontextmanager
    async def failing_authenticated_session(*, verified_user: AuthenticatedUser):
        db = AsyncMock()
        db.execute.side_effect = _make_dbapi_error("42501", "permission denied for table messages")
        yield db

    monkeypatch.setattr(sse_module, "service_role_session", fake_service_role_session)
    monkeypatch.setattr(sse_module, "authenticated_user_session", failing_authenticated_session)

    events = [
        ev async for ev in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id=TEST_USER_ID,
            poll_interval=0.005,
        )
    ]

    parsed = _parse_sse_events(events)
    assert [name for name, _ in parsed] == ["accepted", "failed"]
    terminal = parsed[-1][1]
    assert terminal["status"] == "failed"
    assert terminal["generation_status"] == "failed"
    assert terminal["message_id"] == str(asst_msg_id)
    assert "Unable to retrieve the finalized response" in terminal["error"]
    assert "permission denied" not in terminal["error"].lower()


@pytest.mark.asyncio
async def test_sse_terminal_message_rls_hidden_row_emits_failed_not_empty_completed(monkeypatch):
    """If RLS hides the terminal assistant message row, stream must emit failed rather than empty completed."""
    from app.services import chat_generation_sse as sse_module

    asst_msg_id = uuid.uuid4()

    @contextlib.asynccontextmanager
    async def fake_service_role_session(*, verified_user: AuthenticatedUser | None = None):
        db = AsyncMock()

        async def _exec(stmt, params=None):
            sql = str(stmt)
            res = MagicMock()
            if "FROM public.chat_generation_runs" in sql:
                res.mappings().fetchone.return_value = {
                    "state": "completed",
                    "assistant_message_id": asst_msg_id,
                    "cancel_reason": None,
                    "conversation_id": TEST_CONV_ID,
                    "user_id": TEST_USER_ID,
                }
            else:
                res.mappings().fetchone.return_value = None
            return res

        db.execute.side_effect = _exec
        yield db

    @contextlib.asynccontextmanager
    async def empty_authenticated_session(*, verified_user: AuthenticatedUser):
        db = AsyncMock()
        res = MagicMock()
        res.mappings().fetchone.return_value = None
        db.execute.return_value = res
        yield db

    monkeypatch.setattr(sse_module, "service_role_session", fake_service_role_session)
    monkeypatch.setattr(sse_module, "authenticated_user_session", empty_authenticated_session)

    events = [
        ev async for ev in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id=TEST_USER_ID,
            poll_interval=0.005,
        )
    ]

    parsed = _parse_sse_events(events)
    assert [name for name, _ in parsed] == ["accepted", "failed"]
    assert parsed[-1][1]["status"] == "failed"


@pytest.mark.asyncio
async def test_sse_rejects_missing_or_invalid_user_identity():
    """Missing or non-UUID user identity fails safely before issuing database queries."""
    from app.db.session import authenticated_user_session

    with pytest.raises(ValueError, match="valid verified user_id"):
        async for _ in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id=None,  # type: ignore[arg-type]
        ):
            pass

    with pytest.raises(ValueError, match="valid verified user_id"):
        async for _ in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id="not-a-uuid",  # type: ignore[arg-type]
        ):
            pass

    with pytest.raises(ValueError, match="AuthenticatedUser"):
        async with authenticated_user_session(verified_user=None):  # type: ignore[arg-type]
            pass


def test_legacy_v15_sse_event_format_and_client_compatibility():
    """Legacy v15 SSE formatting and frontend dual-protocol parsing remain intact."""
    from app.services.chat_generation_sse import format_sse

    legacy_done = format_sse("done", {"message_id": "m-1", "content": "ok", "citations": []})
    assert legacy_done.startswith("event: done\ndata: ")
    assert legacy_done.endswith("\n\n")

    api_ts_path = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib" / "api.ts"
    api_ts = api_ts_path.read_text(encoding="utf-8")
    for legacy_event in ('eventName === "status"', 'eventName === "token"', 'eventName === "done"', 'eventName === "error"'):
        assert legacy_event in api_ts
    for c2_event in ('eventName === "accepted"', 'eventName === "completed"', 'eventName === "incomplete"', 'eventName === "interrupted"', 'eventName === "failed"'):
        assert c2_event in api_ts


@pytest.mark.asyncio
async def test_sse_terminal_message_fetch_under_production_messages_acl_live_pg(monkeypatch):
    """Live disposable PG proof reproducing Production ACL: service_role lacks SELECT on public.messages."""
    from sqlalchemy.engine import make_url
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    from app.db import session as db_session_module
    from app.db.session import _ServiceRoleSyncSession
    from app.services import chat_generation_sse as sse_module

    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run live Production ACL SSE regression test")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    ephemeral_db = f"codex_sse_acl_{uuid.uuid4().hex[:12]}"
    admin_engine = create_async_engine(database_url, isolation_level="AUTOCOMMIT")
    db_url = make_url(database_url).set(database=ephemeral_db)
    test_engine = None

    owner_id = uuid.uuid4()
    intruder_id = uuid.uuid4()
    ws_id = uuid.uuid4()
    conv_id = uuid.uuid4()
    gen_id = uuid.uuid4()
    user_msg_id = uuid.uuid4()
    asst_msg_id = uuid.uuid4()

    try:
        async with admin_engine.connect() as conn:
            await conn.exec_driver_sql(f'CREATE DATABASE "{ephemeral_db}"')

        test_engine = create_async_engine(db_url)
        async with test_engine.begin() as conn:
            # Ensure Supabase-like roles & auth.uid() exist in the ephemeral DB
            await conn.exec_driver_sql("""
                DO $$
                BEGIN
                    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                        CREATE ROLE anon NOLOGIN;
                    END IF;
                    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                        CREATE ROLE authenticated NOLOGIN;
                    END IF;
                    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
                        CREATE ROLE service_role NOLOGIN BYPASSRLS;
                    END IF;
                END $$;
            """)
            await conn.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS auth;")
            await conn.exec_driver_sql("""
                CREATE OR REPLACE FUNCTION auth.uid() RETURNS uuid
                LANGUAGE sql STABLE AS $$
                    SELECT COALESCE(
                        nullif(current_setting('request.jwt.claim.sub', true), ''),
                        (nullif(current_setting('request.jwt.claims', true), '')::jsonb ->> 'sub')
                    )::uuid
                $$;
            """)
            await conn.exec_driver_sql("GRANT USAGE ON SCHEMA auth TO authenticated, service_role;")
            await conn.exec_driver_sql("GRANT EXECUTE ON FUNCTION auth.uid() TO authenticated, service_role;")

            # Minimal Production-equivalent tables & ACLs (one statement per asyncpg call)
            ddl_statements = [
                """
                CREATE TABLE public.conversations (
                    id uuid PRIMARY KEY,
                    workspace_id uuid NOT NULL,
                    user_id uuid NOT NULL
                )
                """,
                """
                CREATE TABLE public.messages (
                    id uuid PRIMARY KEY,
                    conversation_id uuid NOT NULL REFERENCES public.conversations(id) ON DELETE CASCADE,
                    role varchar(32) NOT NULL,
                    content text NOT NULL,
                    citations jsonb DEFAULT '[]'::jsonb,
                    generation_status varchar(16),
                    generation_metadata jsonb,
                    generation_id uuid
                )
                """,
                """
                CREATE TABLE public.chat_generation_runs (
                    generation_id uuid PRIMARY KEY,
                    conversation_id uuid NOT NULL REFERENCES public.conversations(id) ON DELETE CASCADE,
                    user_id uuid NOT NULL,
                    state varchar(24) NOT NULL,
                    assistant_message_id uuid,
                    cancel_reason varchar(48)
                )
                """,
                """
                CREATE TABLE public.chat_generation_subscribers (
                    generation_id uuid NOT NULL REFERENCES public.chat_generation_runs(generation_id) ON DELETE CASCADE,
                    subscriber_id uuid NOT NULL,
                    lease_expires_at timestamptz NOT NULL,
                    PRIMARY KEY (generation_id, subscriber_id)
                )
                """,
                "REVOKE ALL ON TABLE public.conversations, public.messages FROM PUBLIC, anon, authenticated, service_role",
                "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.conversations, public.messages TO authenticated",
                "ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY",
                "ALTER TABLE public.messages ENABLE ROW LEVEL SECURITY",
                "ALTER TABLE public.chat_generation_runs ENABLE ROW LEVEL SECURITY",
                "ALTER TABLE public.chat_generation_subscribers ENABLE ROW LEVEL SECURITY",
                """
                CREATE POLICY "Users can select their own conversations"
                    ON public.conversations FOR SELECT TO authenticated
                    USING (auth.uid() = user_id)
                """,
                """
                CREATE POLICY "Users can select messages in their conversations"
                    ON public.messages FOR SELECT TO authenticated
                    USING (EXISTS (
                        SELECT 1 FROM public.conversations c
                         WHERE c.id = messages.conversation_id
                           AND c.user_id = auth.uid()
                    ))
                """,
                "REVOKE ALL ON TABLE public.chat_generation_runs, public.chat_generation_subscribers FROM PUBLIC, anon, authenticated",
                "GRANT SELECT ON TABLE public.chat_generation_runs, public.chat_generation_subscribers TO authenticated",
                "GRANT ALL ON TABLE public.chat_generation_runs, public.chat_generation_subscribers TO service_role",
                """
                CREATE OR REPLACE FUNCTION public.upsert_chat_generation_subscriber(
                    p_generation_id uuid, p_subscriber_id uuid, p_lease_seconds integer DEFAULT 30
                ) RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, auth, pg_temp AS $$
                BEGIN
                    IF auth.uid() IS NULL THEN RETURN false; END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM public.chat_generation_runs r
                         WHERE r.generation_id = p_generation_id AND r.user_id = auth.uid()
                    ) THEN RETURN false; END IF;
                    INSERT INTO public.chat_generation_subscribers(generation_id, subscriber_id, lease_expires_at)
                    VALUES (p_generation_id, p_subscriber_id, now() + make_interval(secs => p_lease_seconds))
                    ON CONFLICT (generation_id, subscriber_id) DO UPDATE SET lease_expires_at = EXCLUDED.lease_expires_at;
                    RETURN true;
                END;
                $$
                """,
                """
                CREATE OR REPLACE FUNCTION public.release_chat_generation_subscriber(
                    p_generation_id uuid, p_subscriber_id uuid
                ) RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, auth, pg_temp AS $$
                BEGIN
                    IF auth.uid() IS NULL THEN RETURN false; END IF;
                    DELETE FROM public.chat_generation_subscribers s
                     USING public.chat_generation_runs r
                     WHERE s.generation_id = p_generation_id
                       AND s.subscriber_id = p_subscriber_id
                       AND r.generation_id = s.generation_id
                       AND r.user_id = auth.uid();
                    RETURN true;
                END;
                $$
                """,
                "REVOKE ALL ON FUNCTION public.upsert_chat_generation_subscriber(uuid, uuid, integer) FROM PUBLIC, anon",
                "REVOKE ALL ON FUNCTION public.release_chat_generation_subscriber(uuid, uuid) FROM PUBLIC, anon",
                "GRANT EXECUTE ON FUNCTION public.upsert_chat_generation_subscriber(uuid, uuid, integer) TO authenticated, service_role",
                "GRANT EXECUTE ON FUNCTION public.release_chat_generation_subscriber(uuid, uuid) TO authenticated, service_role",
            ]
            for ddl in ddl_statements:
                await conn.exec_driver_sql(ddl)

            # Seed conversation, completed generation run, and finalized assistant message
            await conn.execute(
                text("INSERT INTO public.conversations(id, workspace_id, user_id) VALUES (:cid, :wid, :uid)"),
                {"cid": conv_id, "wid": ws_id, "uid": owner_id},
            )
            await conn.execute(
                text("""
                    INSERT INTO public.messages(id, conversation_id, role, content, citations, generation_status, generation_metadata, generation_id)
                    VALUES
                        (:umid, :cid, 'user', 'Explain theorem 2', '[]'::jsonb, NULL, NULL, NULL),
                        (:amid, :cid, 'assistant', 'Theorem 2 states that ... [Doc: notes.pdf, p. 7].',
                         CAST(:cits AS jsonb), 'completed', CAST(:meta AS jsonb), :gid)
                """),
                {
                    "umid": user_msg_id,
                    "amid": asst_msg_id,
                    "cid": conv_id,
                    "gid": gen_id,
                    "cits": json.dumps([{"source_index": 1, "document_name": "notes.pdf", "page_start": 7, "page_end": 7}]),
                    "meta": json.dumps({"finish_reason": "STOP", "model_version": "gemini-3.5-flash-lite"}),
                },
            )
            await conn.execute(
                text("""
                    INSERT INTO public.chat_generation_runs(generation_id, conversation_id, user_id, state, assistant_message_id)
                    VALUES (:gid, :cid, :uid, 'completed', :amid)
                """),
                {"gid": gen_id, "cid": conv_id, "uid": owner_id, "amid": asst_msg_id},
            )

            # Confirm Production ACL invariant directly in PostgreSQL catalog
            assert await conn.scalar(text("SELECT has_table_privilege('service_role', 'public.messages', 'SELECT')")) is False
            assert await conn.scalar(text("SELECT has_table_privilege('authenticated', 'public.messages', 'SELECT')")) is True

        # Wire real AsyncSessionLocal + ServiceRoleAsyncSessionLocal to the ephemeral DB
        test_auth_maker = async_sessionmaker(
            bind=test_engine, class_=AsyncSession, autocommit=False, autoflush=False, expire_on_commit=False
        )
        test_sr_maker = async_sessionmaker(
            bind=test_engine, class_=AsyncSession, sync_session_class=_ServiceRoleSyncSession,
            autocommit=False, autoflush=False, expire_on_commit=False,
        )
        monkeypatch.setattr(db_session_module, "AsyncSessionLocal", test_auth_maker)
        monkeypatch.setattr(db_session_module, "ServiceRoleAsyncSessionLocal", test_sr_maker)
        monkeypatch.setattr(sse_module, "authenticated_user_session", db_session_module.authenticated_user_session)
        monkeypatch.setattr(sse_module, "service_role_session", db_session_module.service_role_session)

        # 1. Prove service_role directly querying public.messages fails with 42501
        with pytest.raises(DBAPIError) as sr_denied:
            async with db_session_module.service_role_session(
                verified_user=AuthenticatedUser(id=owner_id, email="")
            ) as sr_db:
                await sr_db.execute(text("SELECT content FROM public.messages WHERE id = :id"), {"id": str(asst_msg_id)})
        assert getattr(sr_denied.value.orig, "sqlstate", None) == "42501"

        # 2. Correct owner retrieves full terminal assistant message over SSE WITHOUT service_role SELECT
        owner_events = [
            ev async for ev in stream_generation_lifecycle(
                generation_id=gen_id,
                user_id=owner_id,
                poll_interval=0.005,
            )
        ]
        owner_parsed = _parse_sse_events(owner_events)
        assert [name for name, _ in owner_parsed] == ["accepted", "completed"]
        terminal = owner_parsed[-1][1]
        assert terminal["message_id"] == str(asst_msg_id)
        assert terminal["content"] == "Theorem 2 states that ... [Doc: notes.pdf, p. 7]."
        assert terminal["citations"] == [{"source_index": 1, "document_name": "notes.pdf", "page_start": 7, "page_end": 7}]
        assert terminal["generation_metadata"] == {"finish_reason": "STOP", "model_version": "gemini-3.5-flash-lite"}

        # 3. Intruder cannot read the owner's assistant message via authenticated RLS session
        async with db_session_module.authenticated_user_session(
            verified_user=AuthenticatedUser(id=intruder_id, email="")
        ) as intruder_db:
            intruder_row = (await intruder_db.execute(
                text("SELECT content FROM public.messages WHERE id = :id"),
                {"id": str(asst_msg_id)},
            )).fetchone()
            assert intruder_row is None

        # 4. Intruder calling stream_generation_lifecycle cannot see owner's generation or message
        intruder_events = [
            ev async for ev in stream_generation_lifecycle(
                generation_id=gen_id,
                user_id=intruder_id,
                poll_interval=0.005,
            )
        ]
        intruder_parsed = _parse_sse_events(intruder_events)
        assert [name for name, _ in intruder_parsed] == ["accepted", "failed"]

        # 5. If message fetch hits real PostgreSQL 42501 (e.g. misrouted to service_role), emits failed (never empty completed)
        broken_events = [
            ev async for ev in stream_generation_lifecycle(
                generation_id=gen_id,
                user_id=owner_id,
                poll_interval=0.005,
                authenticated_session_factory=db_session_module.service_role_session,
            )
        ]
        broken_parsed = _parse_sse_events(broken_events)
        assert [name for name, _ in broken_parsed] == ["accepted", "failed"]
        assert broken_parsed[-1][1]["status"] == "failed"
    finally:
        if test_engine is not None:
            await test_engine.dispose()
        async with admin_engine.connect() as conn:
            await conn.exec_driver_sql(f'DROP DATABASE IF EXISTS "{ephemeral_db}" WITH (FORCE)')
        await admin_engine.dispose()
