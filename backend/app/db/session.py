import logging
import json
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import Depends, HTTPException, status
from sqlalchemy import event, text
from sqlalchemy.orm import Session
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from app.core.config import settings
from app.core.security import AuthenticatedUser, get_current_user

logger = logging.getLogger(__name__)

engine = None
AsyncSessionLocal = None
ServiceRoleAsyncSessionLocal = None


class _ServiceRoleSyncSession(Session):
    """Marker class reserved for backend-owned service-role transactions."""


@event.listens_for(Session, "after_begin")
def _apply_rls_context(session: Session, transaction, connection) -> None:
    """Apply the verified request identity to every PostgreSQL transaction.

    SET LOCAL is transaction-scoped, so it is reapplied after service commits and
    cannot leak a user's identity through a pooled connection to another request.
    """
    if isinstance(session, _ServiceRoleSyncSession):
        user_id = session.info.get("_verified_user_id")
        claims = {"role": "service_role", "aud": "service_role"}
        if user_id is not None:
            claims["sub"] = str(user_id)
        connection.exec_driver_sql("SET LOCAL ROLE service_role")
        connection.execute(
            text("SELECT set_config('request.jwt.claims', :claims, true)"),
            {"claims": json.dumps(claims)},
        )
        connection.execute(
            text("SELECT set_config('request.jwt.claim.sub', :user_id, true)"),
            {"user_id": str(user_id) if user_id is not None else ""},
        )
        return

    user_id = session.info.get("rls_user_id")
    claims = {"role": "authenticated", "aud": "authenticated"}
    if user_id is not None:
        claims["sub"] = str(user_id)
    connection.exec_driver_sql("SET LOCAL ROLE authenticated")
    connection.execute(
        text("SELECT set_config('request.jwt.claims', :claims, true)"),
        {"claims": json.dumps(claims)},
    )
    connection.execute(
        text("SELECT set_config('request.jwt.claim.sub', :user_id, true)"),
        {"user_id": str(user_id) if user_id is not None else ""},
    )


if settings.resolved_database_url:
    try:
        engine = create_async_engine(
            settings.resolved_database_url,
            # SQL parameters can contain document text, vectors, and JWT claims.
            echo=False,
            future=True,
            pool_pre_ping=True,
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
            pool_timeout=settings.DB_POOL_TIMEOUT_SECONDS,
        )
        AsyncSessionLocal = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        ServiceRoleAsyncSessionLocal = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            sync_session_class=_ServiceRoleSyncSession,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    except Exception as e:
        logger.warning("Failed to initialize database engine: %s", e)


async def get_db(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> AsyncGenerator[AsyncSession | None, None]:
    """Yields a session with Supabase RLS bound to the verified request user."""
    if AsyncSessionLocal is None:
        if settings.ENVIRONMENT != "development":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database is not configured",
            )
        yield None
        return

    async with AsyncSessionLocal() as session:
        session.info["rls_user_id"] = current_user.id
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def authenticated_user_session(
    *, verified_user: AuthenticatedUser,
) -> AsyncGenerator[AsyncSession, None]:
    """Open an RLS-scoped authenticated session bound to a verified user.

    The SQLAlchemy ``after_begin`` hook applies ``SET LOCAL ROLE authenticated``
    and transaction-local ``request.jwt.claims`` / ``request.jwt.claim.sub``
    from ``session.info["rls_user_id"]`` so ``auth.uid()`` and owner-scoped RLS
    policies are enforced on every transaction.
    """
    if AsyncSessionLocal is None:
        raise RuntimeError("Authenticated database session is not configured")
    if not isinstance(verified_user, AuthenticatedUser) or not isinstance(verified_user.id, uuid.UUID):
        raise ValueError("A verified AuthenticatedUser with a valid UUID is required")

    async with AsyncSessionLocal() as session:
        session.info["rls_user_id"] = verified_user.id
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def service_role_session(
    *, verified_user: AuthenticatedUser | None = None,
) -> AsyncGenerator[AsyncSession, None]:
    """Open an internal service-role session for trusted RPCs.

    Acceptance callers must pass the AuthenticatedUser returned by the verified
    auth dependency, never a user ID read from request data. Worker sessions omit
    the subject and use service_role claims only.
    """
    if ServiceRoleAsyncSessionLocal is None:
        raise RuntimeError("Service-role database session is not configured")

    async with ServiceRoleAsyncSessionLocal() as session:
        session.sync_session.info["_backend_service_role_session"] = True
        session.sync_session.info["_verified_user_id"] = verified_user.id if verified_user else None
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def is_service_role_session(session: AsyncSession) -> bool:
    """Return whether a session came from the internal service-role factory."""
    return isinstance(session.sync_session, _ServiceRoleSyncSession) and bool(
        session.sync_session.info.get("_backend_service_role_session")
    )
