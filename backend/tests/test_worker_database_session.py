from types import SimpleNamespace
import uuid

import pytest
from sqlalchemy.orm import Session

from app.core.security import AuthenticatedUser
from app.db import session as database_session
from app.db.session import _ServiceRoleSyncSession, _apply_rls_context


class _RecordingConnection:
    def __init__(self):
        self.statements = []

    def exec_driver_sql(self, statement):
        self.statements.append((statement, None))

    def execute(self, statement, parameters):
        self.statements.append((str(statement), parameters))


def test_service_role_transaction_uses_backend_role_and_verified_subject():
    user_id = uuid.uuid4()
    session = _ServiceRoleSyncSession()
    session.info["_verified_user_id"] = user_id
    connection = _RecordingConnection()

    _apply_rls_context(session, SimpleNamespace(), connection)

    assert connection.statements[0] == ("SET LOCAL ROLE service_role", None)
    claims = connection.statements[1][1]["claims"]
    assert f'"sub": "{user_id}"' in claims
    assert '"role": "service_role"' in claims
    assert '"aud": "service_role"' in claims
    assert connection.statements[2][1]["user_id"] == str(user_id)


def test_worker_service_role_transaction_has_no_user_subject():
    session = _ServiceRoleSyncSession()
    connection = _RecordingConnection()

    _apply_rls_context(session, SimpleNamespace(), connection)

    assert connection.statements[0] == ("SET LOCAL ROLE service_role", None)
    assert '"role": "service_role"' in connection.statements[1][1]["claims"]
    assert "sub" not in connection.statements[1][1]["claims"]
    assert connection.statements[2][1]["user_id"] == ""


def test_existing_authenticated_transaction_context_is_unchanged():
    user_id = uuid.uuid4()
    session = Session()
    session.info["rls_user_id"] = user_id
    connection = _RecordingConnection()

    _apply_rls_context(session, SimpleNamespace(), connection)

    assert connection.statements[0] == ("SET LOCAL ROLE authenticated", None)
    assert f'"sub": "{user_id}"' in connection.statements[1][1]["claims"]
    assert '"role": "authenticated"' in connection.statements[1][1]["claims"]


@pytest.mark.asyncio
async def test_service_role_session_factory_binds_only_verified_backend_identity(monkeypatch):
    sync_session = _ServiceRoleSyncSession()

    class _FakeAsyncSession:
        def __init__(self):
            self.sync_session = sync_session

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def close(self):
            return None

        async def rollback(self):
            return None

    fake = _FakeAsyncSession()
    monkeypatch.setattr(database_session, "ServiceRoleAsyncSessionLocal", lambda: fake)
    verified_user = AuthenticatedUser(id=uuid.uuid4())

    async with database_session.service_role_session(verified_user=verified_user) as session:
        assert session is fake
        assert database_session.is_service_role_session(session)
        assert session.sync_session.info["_verified_user_id"] == verified_user.id

    assert session.sync_session.info["_backend_service_role_session"] is True
