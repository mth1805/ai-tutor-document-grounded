"""Focused local tests for fenced snapshot-only generation execution."""
import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.llm.base import GenerationOutcome, GenerationTerminal, TextDelta
from app.services import chat_generation_worker as worker_module
from app.services.chat_generation_worker import ChatGenerationWorker


GENERATION_ID = uuid.UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
DISPATCH_TOKEN = uuid.UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
WORKER_TOKEN = uuid.UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")
MESSAGE_ID = uuid.UUID("dddddddd-dddd-4ddd-8ddd-dddddddddddd")


class _Result:
    def __init__(self, row=None, scalar=None):
        self.row = row
        self.value = scalar

    def mappings(self):
        return self

    def first(self):
        return self.row

    def scalar(self):
        return self.value


class _Database:
    def __init__(self, *, cancel=False):
        self.cancel = cancel
        self.statements = []
        self.checkpoints = []
        self.finalized = None

    async def execute(self, statement, params):
        sql = str(statement)
        self.statements.append(sql)
        if "claim_chat_generation_worker" in sql:
            return _Result({"worker_token": WORKER_TOKEN, "worker_epoch": 7, "state": "running"})
        if "read_chat_generation_context_snapshot" in sql:
            return _Result({"snapshot_version": 2, "snapshot_payload": {}, "context_hash": "hash"})
        if "heartbeat_chat_generation_worker_status" in sql:
            if self.cancel:
                return _Result({"state": "cancel_requested", "cancellation_reason": "user_requested"})
            return _Result({"state": "running", "cancellation_reason": None})
        if "checkpoint_chat_generation" in sql:
            self.checkpoints.append(params)
            return _Result(scalar=True)
        if "finalize_chat_generation_worker" in sql:
            self.finalized = params
            return _Result(scalar=MESSAGE_ID)
        raise AssertionError(f"Unexpected RPC: {sql}")

    async def commit(self):
        pass


def _session_factory(db):
    @asynccontextmanager
    async def session():
        yield db
    return session


def _snapshot():
    config = SimpleNamespace(
        provider="mock", model="mock", generation_config_version=1,
        generation_parameters=SimpleNamespace(max_output_tokens=32),
    )
    call = SimpleNamespace(prompt="fixed prompt", generation_config=config, max_output_tokens=32,
                           source_indices=[], group_index=None, stage="answer")
    return SimpleNamespace(
        prompt_plan=[call], generation_path="document", system_instruction="system",
        original_request="Explain it", evidence=[], whole_document_source_chunks=[], web_results=[],
    )


class _Provider:
    def __init__(self, events):
        self.events = events

    async def generate_events(self, **kwargs):
        for event in self.events:
            yield event


@pytest.mark.asyncio
async def test_stream_deltas_are_checkpointed_privately_and_finalized(monkeypatch):
    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    provider = _Provider([TextDelta("Hello"), TextDelta(" world"),
                          GenerationTerminal(GenerationOutcome.COMPLETED, finish_reason="STOP")])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db), provider_factory=lambda config: provider,
        heartbeat_seconds=60, token_counter=lambda text: 1,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert [item["checkpoint_seq"] for item in db.checkpoints] == [1, 2]
    assert [item["partial_content"] for item in db.checkpoints] == ["Hello", "Hello world"]
    assert all(item["safe_partial_content"] == "" for item in db.checkpoints)
    assert db.finalized["terminal_state"] == "completed"
    assert db.finalized["content"] == "Hello world"
    assert db.finalized["worker_token"] == WORKER_TOKEN
    assert not any("chat_generation_runs" in sql and "SELECT" in sql.upper() for sql in db.statements)


@pytest.mark.asyncio
async def test_heartbeat_cancellation_closes_stream_and_finalizes_empty_interruption(monkeypatch):
    db = _Database(cancel=True)
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    entered = asyncio.Event()
    closed = asyncio.Event()

    class BlockingProvider:
        async def generate_events(self, **kwargs):
            try:
                entered.set()
                await asyncio.Event().wait()
                yield TextDelta("never exposed")
            finally:
                closed.set()

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db), provider_factory=lambda config: BlockingProvider(),
        heartbeat_seconds=0.01, token_counter=lambda text: 1,
    )
    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert entered.is_set() and closed.is_set()
    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == "interrupted"
    assert db.finalized["termination_reason"] == "user_cancelled"
    assert db.finalized["content"] == ""


@pytest.mark.asyncio
async def test_unverified_provider_exhaustion_is_not_completed(monkeypatch):
    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    provider = _Provider([TextDelta("possibly partial")])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db), provider_factory=lambda config: provider,
        heartbeat_seconds=60, token_counter=lambda text: 1,
    )

    await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert db.finalized["terminal_state"] == "unverified"
    assert db.finalized["termination_reason"] == "finish_unverified"
    assert db.finalized["content"] == "The response could not be generated. Please try again."


@pytest.mark.asyncio
async def test_worker_authority_is_claimed_and_entry_uses_only_identifiers(monkeypatch):
    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    provider = _Provider([GenerationTerminal(GenerationOutcome.COMPLETED, finish_reason="STOP")])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db), provider_factory=lambda config: provider,
        heartbeat_seconds=60, token_counter=lambda text: 1,
    )

    await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    claim_sql = next(sql for sql in db.statements if "claim_chat_generation_worker" in sql)
    assert "dispatch_token" in claim_sql and "worker_token" not in claim_sql
    assert db.finalized["worker_epoch"] == 7
