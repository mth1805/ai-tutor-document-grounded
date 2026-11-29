"""Unit and integration tests for C2.6 asynchronous chat API, SSE, and cancellation."""
import asyncio
import json
import uuid
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient, ASGITransport

from app.core.security import AuthenticatedUser, get_current_user
from app.db.session import get_db, service_role_session
from app.main import app
from app.services.chat_generation_context import PreparedSnapshot
from app.services.chat_generation_sse import format_sse, stream_generation_lifecycle


TEST_USER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
TEST_CONV_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
TEST_WORKSPACE_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
TEST_GEN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
TEST_USER = AuthenticatedUser(id=TEST_USER_ID, email="tutor_test@example.com")


@pytest.fixture
def mock_user_auth():
    app.dependency_overrides[get_current_user] = lambda: TEST_USER
    yield TEST_USER
    app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture
def mock_db():
    mock_session = AsyncMock()
    app.dependency_overrides[get_db] = lambda: mock_session
    yield mock_session
    app.dependency_overrides.pop(get_db, None)


def _mock_conversation(workspace_id=TEST_WORKSPACE_ID, version=1):
    mock = MagicMock()
    mock.id = TEST_CONV_ID
    mock.user_id = TEST_USER_ID
    mock.workspace_id = workspace_id
    mock.conversation_version = version
    return mock


@pytest.mark.asyncio
async def test_format_sse():
    """Verify that format_sse formats SSE data according to specification."""
    formatted = format_sse("accepted", {"generation_id": str(TEST_GEN_ID), "status": "accepted"})
    assert formatted.startswith("event: accepted\ndata: ")
    assert formatted.endswith("\n\n")
    data = json.loads(formatted.split("data: ")[1].strip())
    assert data["generation_id"] == str(TEST_GEN_ID)
    assert data["status"] == "accepted"


@pytest.mark.asyncio
async def test_stream_chat_direct_clarification(mock_user_auth, mock_db):
    """If reference resolution asks for clarification, return direct SSE completed."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.prepare_generation_context") as mock_prep, \
         patch("app.services.conversation_service.ConversationService.create_message") as mock_create_msg:

        mock_get_conv.return_value = _mock_conversation()
        mock_prep.return_value = {
            "type": "clarification",
            "message": "Which document do you mean: physics.pdf, math.pdf?",
            "normalized_mode": "Detailed Guidance",
        }
        mock_msg = MagicMock()
        mock_msg.id = uuid.uuid4()
        mock_create_msg.return_value = mock_msg

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Explain page 5", "chat_mode": "Detailed Guidance"},
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            text = resp.text
            assert "event: accepted" in text
            assert "event: completed" in text
            assert "Which document do you mean" in text


@pytest.mark.asyncio
async def test_stream_chat_snapshot_acceptance_and_dispatch(mock_user_auth, mock_db):
    """Valid query produces snapshot acceptance, launches dispatch, and returns SSE stream."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.prepare_generation_context") as mock_prep, \
         patch("app.api.v1.chat.accept_generation_snapshot") as mock_accept, \
         patch("app.api.v1.chat.dispatch_generation") as mock_dispatch, \
         patch("app.api.v1.chat.stream_generation_lifecycle") as mock_stream_lifecycle:

        mock_get_conv.return_value = _mock_conversation()
        prepared_mock = MagicMock(spec=PreparedSnapshot)
        mock_prep.return_value = {
            "type": "snapshot",
            "prepared": prepared_mock,
            "normalized_mode": "Detailed Guidance",
            "fingerprint": "a" * 64,
            "selected_document_ids": [],
        }
        mock_accept.return_value = {"generation_id": TEST_GEN_ID, "state": "queued"}

        async def _fake_stream(*args, **kwargs):
            yield format_sse("accepted", {"generation_id": str(TEST_GEN_ID), "status": "accepted"})
            yield format_sse("queued", {"generation_id": str(TEST_GEN_ID), "status": "queued"})
            yield format_sse("completed", {"generation_id": str(TEST_GEN_ID), "status": "completed", "content": "Done"})

        mock_stream_lifecycle.side_effect = _fake_stream

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Explain mitosis", "chat_mode": "Detailed Guidance"},
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            text = resp.text
            assert "event: accepted" in text
            assert "event: completed" in text
            assert mock_accept.called
            # Give loop a brief moment to run created task
            await asyncio.sleep(0.05)
            assert mock_dispatch.called


@pytest.mark.asyncio
async def test_cancel_endpoint_unauthorized_conversation(mock_user_auth, mock_db):
    """Cancelling a generation in an unowned or nonexistent conversation returns 404."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv:
        mock_get_conv.return_value = None

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 404


@pytest.mark.asyncio
async def test_cancel_endpoint_wrong_user_or_conversation(mock_user_auth, mock_db):
    """Cancelling a generation that belongs to another user or conversation returns 403."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.service_role_session") as mock_srs:

        mock_get_conv.return_value = _mock_conversation()
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db

        # Row returns different user_id
        res_mock = MagicMock()
        res_mock.mappings().fetchone.return_value = {
            "generation_id": TEST_GEN_ID,
            "conversation_id": TEST_CONV_ID,
            "user_id": uuid.uuid4(),  # Different user
            "state": "running",
        }
        fake_db.execute.return_value = res_mock

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 403


@pytest.mark.asyncio
async def test_cancel_endpoint_success(mock_user_auth, mock_db):
    """Cancelling an active generation invokes cancel RPC and returns updated status."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.service_role_session") as mock_srs:

        mock_get_conv.return_value = _mock_conversation()
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db

        # 1st query verifies ownership
        res_owner = MagicMock()
        res_owner.mappings().fetchone.return_value = {
            "generation_id": TEST_GEN_ID,
            "conversation_id": TEST_CONV_ID,
            "user_id": TEST_USER_ID,
            "state": "running",
        }
        # 2nd query set_config
        # 3rd query cancel RPC
        res_cancel = MagicMock()
        res_cancel.mappings().fetchone.return_value = {
            "state": "cancel_requested",
            "assistant_message_id": None,
        }
        fake_db.execute.side_effect = [res_owner, MagicMock(), res_cancel]

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["generation_id"] == str(TEST_GEN_ID)
            assert data["status"] == "cancel_requested"
            assert data["assistant_message_id"] is None


@pytest.mark.asyncio
async def test_sse_subscriber_lease_and_release():
    """Verify stream_generation_lifecycle registers subscriber and cleans up in finally."""
    fake_db = AsyncMock()
    statements = []

    async def _fake_exec(query, params=None):
        sql = str(query)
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

    fake_db.execute.side_effect = _fake_exec

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    events = []
    async for event in stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.01,
    ):
        events.append(event)

    assert any("upsert_chat_generation_subscriber" in s for s in statements)
    assert any("release_chat_generation_subscriber" in s for s in statements)
    assert len(events) >= 2  # accepted + completed
    assert "event: accepted" in events[0]
    assert "event: completed" in events[-1]
