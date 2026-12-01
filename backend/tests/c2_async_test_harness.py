"""In-memory C2 asynchronous generation harness for offline API tests.

Executes the real C2 pipeline end-to-end without touching remote Supabase or Modal:
  POST /chat -> prepare_generation_context -> accept_generation_snapshot
  -> ChatGenerationWorker.run -> finalize_chat_generation_worker
  -> stream_generation_lifecycle -> GET /messages
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.security import AuthenticatedUser
from app.db.session import _ServiceRoleSyncSession
from app.llm import get_llm_provider
from app.models.message import Message
from app.services.chat_generation_worker import ChatGenerationWorker
from app.services.conversation_service import (
    ActiveGenerationConflictError,
    _IN_MEMORY_CONVERSATIONS,
    _IN_MEMORY_MESSAGES,
)


class _FakeResult:
    def __init__(self, row: dict[str, Any] | None = None, scalar: Any = None):
        self._row = row
        self._scalar = scalar

    def mappings(self):
        return self

    def one(self):
        if self._row is None:
            raise LookupError("No row returned")
        return self._row

    def first(self):
        return self._row

    def fetchone(self):
        return self._row

    def scalar(self):
        return self._scalar


class InMemoryC2Store:
    """Minimal faithful in-memory backing store for C2 generation RPCs."""

    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, dict[str, Any]] = {}
        self.snapshots: dict[uuid.UUID, dict[str, Any]] = {}
        self.checkpoints: dict[uuid.UUID, list[dict[str, Any]]] = {}
        self.subscribers: dict[uuid.UUID, set[str]] = {}
        self.worker_tasks: list[asyncio.Task[Any]] = []


class _InMemoryServiceRoleSession:
    def __init__(self, store: InMemoryC2Store, verified_user: AuthenticatedUser | None = None):
        self._store = store
        self.sync_session = _ServiceRoleSyncSession()
        self.sync_session.info["_backend_service_role_session"] = True
        self.sync_session.info["_verified_user_id"] = verified_user.id if verified_user else None

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        sql = str(statement)
        p = params or {}

        if "create_direct_chat_reply_messages" in sql:
            conv_id = uuid.UUID(str(p["conversation_id"]))
            user_id = uuid.UUID(str(p["user_id"]))
            conv = _IN_MEMORY_CONVERSATIONS.get(conv_id)
            if conv is None or conv.user_id != user_id:
                raise PermissionError("conversation not found or unauthorized")
            active = next(
                (
                    run for run in self._store.runs.values()
                    if run["conversation_id"] == conv_id
                    and run["state"] in ("queued", "dispatching", "running", "cancel_requested")
                ),
                None,
            )
            if active is not None:
                raise ActiveGenerationConflictError(
                    "An active generation is already in progress for this conversation."
                )
            raw_citations = p.get("assistant_citations")
            citations = json.loads(raw_citations) if isinstance(raw_citations, str) else (raw_citations or [])
            raw_meta = p.get("assistant_generation_metadata")
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
            now = datetime.now(timezone.utc)
            user_msg = Message(
                id=uuid.uuid4(),
                conversation_id=conv_id,
                role="user",
                content=str(p["user_content"]).strip(),
                citations=[],
                generation_status=None,
                generation_metadata=None,
                created_at=now,
            )
            assistant_msg = Message(
                id=uuid.uuid4(),
                conversation_id=conv_id,
                role="assistant",
                content=str(p["assistant_content"]).strip(),
                citations=citations,
                generation_status=str(p["assistant_generation_status"]),
                generation_metadata=meta,
                created_at=now + timedelta(microseconds=1),
            )
            _IN_MEMORY_MESSAGES[user_msg.id] = user_msg
            _IN_MEMORY_MESSAGES[assistant_msg.id] = assistant_msg
            conv.updated_at = assistant_msg.created_at
            if hasattr(conv, "conversation_version") and conv.conversation_version is not None:
                conv.conversation_version += 2
            return _FakeResult({
                "user_message_id": user_msg.id,
                "assistant_message_id": assistant_msg.id,
            })

        if "create_chat_generation_with_snapshot" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            conv_id = uuid.UUID(str(p["conversation_id"]))
            user_id = uuid.UUID(str(p["user_id"]))
            snapshot_payload = json.loads(p["snapshot"]) if isinstance(p["snapshot"], str) else p["snapshot"]
            expected_selected = list(dict.fromkeys(
                str(v) for v in (p.get("document_id"), p.get("active_document_id")) if v is not None
            ))
            if snapshot_payload.get("selected_document_ids") != expected_selected:
                raise ValueError("snapshot document selection does not match the request")
            now = datetime.now(timezone.utc)
            user_msg = Message(
                id=uuid.uuid4(),
                conversation_id=conv_id,
                role="user",
                content=str(p["content"]).strip(),
                citations=[],
                generation_status=None,
                generation_metadata=None,
                created_at=now,
            )
            _IN_MEMORY_MESSAGES[user_msg.id] = user_msg
            conv = _IN_MEMORY_CONVERSATIONS.get(conv_id)
            if conv is not None:
                conv.updated_at = now
                if hasattr(conv, "conversation_version") and conv.conversation_version is not None:
                    conv.conversation_version += 1

            dispatch_token = uuid.uuid4()
            self._store.runs[gen_id] = {
                "generation_id": gen_id,
                "conversation_id": conv_id,
                "user_id": user_id,
                "user_message_id": user_msg.id,
                "state": "queued",
                "dispatch_token": dispatch_token,
                "worker_token": None,
                "worker_epoch": 0,
                "assistant_message_id": None,
                "cancel_reason": None,
                "termination_reason": None,
                "generation_metadata": None,
            }
            self._store.snapshots[gen_id] = {
                "snapshot_version": int(p["snapshot_version"]),
                "snapshot_payload": snapshot_payload,
                "context_hash": str(p["context_hash"]),
            }
            return _FakeResult({
                "generation_id": gen_id,
                "state": "queued",
                "user_message_id": user_msg.id,
                "reused": False,
            })

        if "claim_chat_generation_worker" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            run = self._store.runs.get(gen_id)
            if not run:
                return _FakeResult(None)
            worker_token = uuid.uuid4()
            run["worker_token"] = worker_token
            run["worker_epoch"] += 1
            run["state"] = "running"
            return _FakeResult({
                "worker_token": worker_token,
                "worker_epoch": run["worker_epoch"],
                "state": "running",
            })

        if "read_chat_generation_context_snapshot" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            run = self._store.runs.get(gen_id)
            snap = self._store.snapshots.get(gen_id)
            if (
                not run
                or not snap
                or run["worker_token"] != p.get("worker_token")
                or run["worker_epoch"] != p.get("worker_epoch")
            ):
                return _FakeResult(None)
            return _FakeResult(dict(snap))

        if "heartbeat_chat_generation_worker_status" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            run = self._store.runs.get(gen_id)
            if (
                not run
                or run["worker_token"] != p.get("worker_token")
                or run["worker_epoch"] != p.get("worker_epoch")
            ):
                return _FakeResult(None)
            return _FakeResult({"state": run["state"], "cancellation_reason": run["cancel_reason"]})

        if "checkpoint_chat_generation" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            run = self._store.runs.get(gen_id)
            if (
                not run
                or run["state"] != "running"
                or run["worker_token"] != p.get("worker_token")
                or run["worker_epoch"] != p.get("worker_epoch")
            ):
                return _FakeResult(scalar=False)
            existing = self._store.checkpoints.get(gen_id, [])
            current_seq = int(existing[-1]["checkpoint_seq"]) if existing else 0
            if int(p["checkpoint_seq"]) != current_seq + 1:
                return _FakeResult(scalar=False)
            self._store.checkpoints.setdefault(gen_id, []).append(dict(p))
            return _FakeResult(scalar=True)

        if "finalize_chat_generation_worker" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            run = self._store.runs.get(gen_id)
            if not run:
                return _FakeResult(scalar=None)
            if run["state"] in ("completed", "incomplete", "interrupted", "blocked", "failed", "unverified"):
                return _FakeResult(scalar=run["assistant_message_id"])
            raw_citations = p.get("citations")
            citations = json.loads(raw_citations) if isinstance(raw_citations, str) else (raw_citations or [])
            raw_meta = p.get("metadata")
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
            now = datetime.now(timezone.utc)
            asst_msg = Message(
                id=uuid.uuid4(),
                conversation_id=run["conversation_id"],
                role="assistant",
                content=str(p.get("content") or ""),
                citations=citations,
                generation_status=str(p["terminal_state"]),
                generation_metadata=meta,
                generation_id=gen_id,
                created_at=now,
            )
            _IN_MEMORY_MESSAGES[asst_msg.id] = asst_msg
            run["state"] = str(p["terminal_state"])
            run["termination_reason"] = str(p["termination_reason"])
            run["assistant_message_id"] = asst_msg.id
            run["generation_metadata"] = meta
            return _FakeResult(scalar=asst_msg.id)

        if "upsert_chat_generation_subscriber" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            self._store.subscribers.setdefault(gen_id, set()).add(str(p["subscriber_id"]))
            return _FakeResult(scalar=True)

        if "release_chat_generation_subscriber" in sql:
            gen_id = uuid.UUID(str(p["generation_id"]))
            self._store.subscribers.get(gen_id, set()).discard(str(p["subscriber_id"]))
            return _FakeResult(scalar=True)

        if "FROM public.chat_generation_runs" in sql:
            if "conversation_id = :conversation_id" in sql and "generation_id" not in p:
                conv_id = uuid.UUID(str(p["conversation_id"]))
                active = next(
                    (
                        run for run in self._store.runs.values()
                        if run["conversation_id"] == conv_id
                        and run["state"] in ("queued", "dispatching", "running", "cancel_requested")
                    ),
                    None,
                )
                return _FakeResult({"generation_id": active["generation_id"]} if active else None)
            gen_id = uuid.UUID(str(p["generation_id"]))
            run = self._store.runs.get(gen_id)
            if not run:
                return _FakeResult(None)
            if "user_id" in p and str(run["user_id"]) != str(p["user_id"]):
                return _FakeResult(None)
            return _FakeResult({
                "generation_id": run["generation_id"],
                "conversation_id": run["conversation_id"],
                "user_id": run["user_id"],
                "state": run["state"],
                "assistant_message_id": run["assistant_message_id"],
                "cancel_reason": run["cancel_reason"],
            })

        if "FROM public.messages" in sql:
            msg_id = uuid.UUID(str(p["msg_id"]))
            msg = _IN_MEMORY_MESSAGES.get(msg_id)
            if not msg:
                return _FakeResult(None)
            return _FakeResult({
                "id": msg.id,
                "content": msg.content,
                "citations": msg.citations,
                "generation_status": msg.generation_status,
                "generation_metadata": msg.generation_metadata,
            })

        raise AssertionError(f"Unexpected SQL in InMemoryC2Store: {sql}")

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None


def install_c2_async_harness(monkeypatch) -> InMemoryC2Store:
    """Patch C2 API session/dispatcher to run the real ChatGenerationWorker in-memory."""
    from app.api.v1 import chat as chat_router_module
    from app.services import chat_generation_sse as sse_module

    store = InMemoryC2Store()

    @contextlib.asynccontextmanager
    async def fake_service_role_session(*, verified_user: AuthenticatedUser | None = None):
        yield _InMemoryServiceRoleSession(store, verified_user=verified_user)

    async def fake_dispatch(generation_id: uuid.UUID) -> bool:
        run = store.runs.get(generation_id)
        if not run:
            return False
        worker = ChatGenerationWorker(
            session_factory=fake_service_role_session,
            provider_factory=lambda _cfg: get_llm_provider(),
            heartbeat_seconds=60.0,
            token_counter=lambda value: max(1, len(value.split())),
        )
        await worker.run(generation_id, run["dispatch_token"])
        return True

    orig_stream = sse_module.stream_generation_lifecycle

    def fast_stream_generation_lifecycle(*args, **kwargs):
        kwargs.setdefault("poll_interval", 0.005)
        kwargs.setdefault("session_factory", fake_service_role_session)
        return orig_stream(*args, **kwargs)

    monkeypatch.setattr(chat_router_module, "service_role_session", fake_service_role_session)
    monkeypatch.setattr(sse_module, "service_role_session", fake_service_role_session)
    monkeypatch.setattr(chat_router_module, "stream_generation_lifecycle", fast_stream_generation_lifecycle)
    monkeypatch.setattr(chat_router_module, "dispatch_generation", fake_dispatch)
    return store
