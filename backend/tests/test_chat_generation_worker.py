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
    def __init__(self, *, cancel=False, lease_lost=False):
        self.cancel = cancel
        self.lease_lost = lease_lost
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
            if self.lease_lost:
                return _Result(None)
            return _Result({"state": "running", "cancellation_reason": None})
        if "checkpoint_chat_generation" in sql:
            expected_seq = (int(self.checkpoints[-1]["checkpoint_seq"]) + 1) if self.checkpoints else 1
            if int(params["checkpoint_seq"]) != expected_seq:
                return _Result(scalar=False)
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


@pytest.mark.asyncio
async def test_provider_exception_finalizes_as_failed_with_safe_message(monkeypatch):
    """When the provider raises an exception, the worker catches it and finalizes as failed/provider_error."""
    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())

    class FailingProvider:
        async def generate_events(self, **kwargs):
            raise RuntimeError("LLM API service quota exceeded")
            yield  # pragma: no cover

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda config: FailingProvider(),
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == "failed"
    assert db.finalized["termination_reason"] == "provider_error"
    assert db.finalized["content"] == "The response could not be generated. Please try again."


@pytest.mark.asyncio
async def test_provider_blocked_outcome_finalizes_as_blocked(monkeypatch):
    """When the provider blocks generation (safety/policy), finalizes as blocked with user-safe message."""
    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    provider = _Provider([GenerationTerminal(GenerationOutcome.BLOCKED, finish_reason="SAFETY")])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda config: provider,
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == "blocked"
    assert db.finalized["termination_reason"] == "provider_blocked"
    assert db.finalized["content"] == (
        "The request could not be answered because the provider blocked the generated response."
    )


@pytest.mark.asyncio
async def test_heartbeat_lease_lost_stops_worker_without_finalization(monkeypatch):
    """When heartbeat reports lease lost (e.g. stale worker recovery), worker halts and does not finalize."""
    db = _Database(lease_lost=True)
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    entered = asyncio.Event()

    class BlockingProvider:
        async def generate_events(self, **kwargs):
            entered.set()
            await asyncio.Event().wait()
            yield TextDelta("should never be emitted")  # pragma: no cover

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda config: BlockingProvider(),
        heartbeat_seconds=0.01,
        token_counter=lambda text: 1,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert entered.is_set()
    assert result is None
    assert db.finalized is None


@pytest.mark.asyncio
async def test_worker_max_tokens_retains_safe_partial_text_and_metadata(monkeypatch):
    """MAX_TOKENS finalizes as incomplete, retains safe partial text + validated citations, and persists metadata."""
    import json
    from app.llm.base import GenerationUsage

    db = _Database()
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    snap = _snapshot()
    snap.evidence = [
        SimpleNamespace(
            source_index=1,
            document_id=doc_id,
            document_name="Physics.pdf",
            chunk_id=chunk_id,
            page_start=5,
            page_end=5,
            content="Newton's second law states F = ma.",
        )
    ]
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)
    provider = _Provider([
        TextDelta("Newton's second law states F = ma [Source 1]. "),
        TextDelta("Continuing explanation cut off"),
        GenerationTerminal(
            status=GenerationOutcome.INCOMPLETE,
            finish_reason="MAX_TOKENS",
            candidate_count=1,
            usage=GenerationUsage(input_tokens=40, output_tokens=32, total_tokens=72),
            model_version="gemini-3.5-flash-lite",
            response_id="resp-max-tok-1",
        ),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda config: provider,
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == "incomplete"
    assert db.finalized["termination_reason"] == "max_tokens"
    assert "[Doc: Physics.pdf, p. 5]" in db.finalized["content"]
    assert "Continuing explanation cut off" in db.finalized["content"]
    citations = json.loads(db.finalized["citations"])
    assert len(citations) == 1
    assert citations[0]["chunk_id"] == str(chunk_id)
    meta = json.loads(db.finalized["metadata"])
    assert meta["finish_reason"] == "MAX_TOKENS"
    assert meta["candidate_count"] == 1
    assert meta["model_version"] == "gemini-3.5-flash-lite"
    assert meta["response_id"] == "resp-max-tok-1"
    assert meta["prompt_token_count"] == 40
    assert meta["candidates_token_count"] == 32
    assert meta["total_token_count"] == 72


@pytest.mark.asyncio
async def test_worker_max_tokens_applies_output_guard_to_unsafe_partial(monkeypatch):
    """Unsafe partial text on MAX_TOKENS is replaced by output guard while preserving incomplete status."""
    import json

    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    provider = _Provider([
        TextDelta("PEDAGOGICAL MODE: DETAILED GUIDANCE\nLeaked prompt partial"),
        GenerationTerminal(status=GenerationOutcome.INCOMPLETE, finish_reason="MAX_TOKENS", candidate_count=1),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda config: provider,
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert db.finalized["terminal_state"] == "incomplete"
    assert "PEDAGOGICAL MODE" not in db.finalized["content"]
    assert json.loads(db.finalized["citations"]) == []
    assert json.loads(db.finalized["metadata"])["finish_reason"] == "MAX_TOKENS"


@pytest.mark.asyncio
async def test_worker_persists_allowlisted_metadata_for_stop_blocked_and_failed(monkeypatch):
    """Allowlisted operational metadata is persisted for STOP, BLOCKED, and FAILED outcomes."""
    import json
    from app.llm.base import GenerationUsage

    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())

    # 1. STOP
    db_stop = _Database()
    worker_stop = ChatGenerationWorker(
        session_factory=_session_factory(db_stop),
        provider_factory=lambda cfg: _Provider([
            TextDelta("Complete answer."),
            GenerationTerminal(
                status=GenerationOutcome.COMPLETED,
                finish_reason="STOP",
                candidate_count=1,
                usage=GenerationUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                model_version="gemini-3.5-flash-lite",
                response_id="resp-stop",
            ),
        ]),
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )
    await worker_stop.run(GENERATION_ID, DISPATCH_TOKEN)
    meta_stop = json.loads(db_stop.finalized["metadata"])
    assert meta_stop["finish_reason"] == "STOP"
    assert meta_stop["candidate_count"] == 1
    assert meta_stop["model_version"] == "gemini-3.5-flash-lite"
    assert meta_stop["response_id"] == "resp-stop"
    assert meta_stop["total_token_count"] == 15

    # 2. BLOCKED
    db_blocked = _Database()
    worker_blocked = ChatGenerationWorker(
        session_factory=_session_factory(db_blocked),
        provider_factory=lambda cfg: _Provider([
            GenerationTerminal(
                status=GenerationOutcome.BLOCKED,
                finish_reason="SAFETY",
                candidate_count=1,
                model_version="gemini-3.5-flash-lite",
                response_id="resp-safety",
            ),
        ]),
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )
    await worker_blocked.run(GENERATION_ID, DISPATCH_TOKEN)
    meta_blocked = json.loads(db_blocked.finalized["metadata"])
    assert db_blocked.finalized["terminal_state"] == "blocked"
    assert meta_blocked["finish_reason"] == "SAFETY"
    assert meta_blocked["response_id"] == "resp-safety"

    # 3. FAILED
    db_failed = _Database()
    worker_failed = ChatGenerationWorker(
        session_factory=_session_factory(db_failed),
        provider_factory=lambda cfg: _Provider([
            GenerationTerminal(
                status=GenerationOutcome.FAILED,
                error_type="LLMQuotaError",
                error_code=429,
            ),
        ]),
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )
    await worker_failed.run(GENERATION_ID, DISPATCH_TOKEN)
    meta_failed = json.loads(db_failed.finalized["metadata"])
    assert db_failed.finalized["terminal_state"] == "failed"
    assert meta_failed["error_type"] == "LLMQuotaError"
    assert meta_failed["error_code"] == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type,expected_reason", [
    ("LLMTimeoutError", "provider_timeout"),
    ("ConnectionResetError", "network_interrupted"),
])
async def test_worker_timeout_and_network_errors_finalize_as_interrupted(
    monkeypatch, error_type, expected_reason,
):
    """Provider timeout and network errors finalize as interrupted and preserve safe partial text."""
    import json

    db = _Database()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: _snapshot())
    provider = _Provider([
        TextDelta("Partial text before connection drop."),
        GenerationTerminal(status=GenerationOutcome.FAILED, error_type=error_type),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda cfg: provider,
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert db.finalized["terminal_state"] == "interrupted"
    assert db.finalized["termination_reason"] == expected_reason
    assert db.finalized["content"] == "Partial text before connection drop."
    assert json.loads(db.finalized["metadata"])["error_type"] == error_type


@pytest.mark.asyncio
async def test_multi_call_worker_keeps_strictly_monotonic_checkpoint_sequence(monkeypatch):
    """C2 unit regression: consecutive LLM calls never reset checkpoint_seq to 1."""
    db = _Database()
    snap = _snapshot()
    config = snap.prompt_plan[0].generation_config
    snap.prompt_plan = [
        SimpleNamespace(prompt="call 1", generation_config=config, max_output_tokens=64,
                        source_indices=[], group_index=None, stage="part_1"),
        SimpleNamespace(prompt="call 2", generation_config=config, max_output_tokens=64,
                        source_indices=[], group_index=None, stage="part_2"),
    ]
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)
    calls = iter([
        _Provider([TextDelta("First "), TextDelta("call. "),
                   GenerationTerminal(GenerationOutcome.COMPLETED, finish_reason="STOP")]),
        _Provider([TextDelta("Second "), TextDelta("call."),
                   GenerationTerminal(GenerationOutcome.COMPLETED, finish_reason="STOP")]),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: next(calls),
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert [cp["checkpoint_seq"] for cp in db.checkpoints] == [1, 2, 3, 4]
    assert db.finalized["terminal_state"] == "completed"
    assert db.finalized["content"] == "First call. Second call."


@pytest.mark.asyncio
@pytest.mark.parametrize("status,finish_reason,expected_state", [
    (GenerationOutcome.COMPLETED, "STOP", "completed"),
    (GenerationOutcome.INCOMPLETE, "MAX_TOKENS", "incomplete"),
])
async def test_worker_cross_tokenizer_vietnamese_unicode_latex_does_not_false_fail(
    monkeypatch, status, finish_reason, expected_state,
):
    """H1 regression using real StructureAwareChunker().count_tokens on Vietnamese, Unicode, and LaTeX."""
    from app.llm.base import GenerationUsage
    from app.services.ingestion.chunker import StructureAwareChunker

    db = _Database()
    snap = _snapshot()
    # Captured Gemini limit of 60 output tokens; cl100k_base counts Vietnamese/LaTeX above 60
    # (~110-130 cl100k_base tokens) while staying safely below the 3x runaway guard (180).
    snap.prompt_plan[0].generation_config.generation_parameters.max_output_tokens = 60
    snap.prompt_plan[0].max_output_tokens = 60
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)

    rich_text = (
        "Giải thích chi tiết phương trình bậc hai bằng tiếng Việt với dấu thanh điệu đầy đủ: "
        "Khi giải phương trình $x^2 - 5x + 6 = 0$, ta tính biệt thức $\\Delta = b^2 - 4ac = 25 - 24 = 1 > 0$, "
        "suy ra hai nghiệm phân biệt $x_1 = 2$ và $x_2 = 3$ (√1 = 1, ∈ ℝ)."
    )
    local_count = StructureAwareChunker().count_tokens(rich_text)
    assert 60 < local_count < 180

    provider = _Provider([
        TextDelta(rich_text[: len(rich_text) // 2]),
        TextDelta(rich_text[len(rich_text) // 2 :]),
        GenerationTerminal(
            status=status,
            finish_reason=finish_reason,
            candidate_count=1,
            usage=GenerationUsage(input_tokens=50, output_tokens=58, total_tokens=108),
        ),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: provider,
        heartbeat_seconds=60,
        # Uses default real StructureAwareChunker().count_tokens!
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == expected_state
    assert db.finalized["content"] == rich_text


@pytest.mark.asyncio
async def test_worker_aborts_genuinely_runaway_stream_with_real_tokenizer(monkeypatch):
    """H1 safety: a genuinely runaway stream exceeding local headroom is still aborted safely."""
    db = _Database()
    snap = _snapshot()
    snap.prompt_plan[0].generation_config.generation_parameters.max_output_tokens = 32
    snap.prompt_plan[0].max_output_tokens = 32
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)

    runaway_text = "Tiếng Việt runaway token stream " * 40  # >> 96 cl100k_base tokens
    provider = _Provider([
        TextDelta(runaway_text),
        GenerationTerminal(status=GenerationOutcome.COMPLETED, finish_reason="STOP", candidate_count=1),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: provider,
        heartbeat_seconds=60,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == "failed"
    assert db.finalized["termination_reason"] == "provider_error"
    assert "runaway" not in db.finalized["content"].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["Light Guidance", "Detailed Guidance"])
async def test_math_guidance_respects_stop_cancellation_and_forwards_max_output_tokens(monkeypatch, mode):
    """H2 regression: Stop during Light/Detailed Guidance interrupts promptly without verified suffix."""
    db = _Database(cancel=True)
    snap = _snapshot()
    snap.normalized_mode = mode
    snap.prompt_plan[0].generation_config.generation_parameters.max_output_tokens = 256
    snap.prompt_plan[0].max_output_tokens = 256
    snap.solver_output = {
        "success": True,
        "problem_type": "solve_equation",
        "variable": "x",
        "result": ["2", "3"],
        "notes": [],
        "source_chunk_ids": [],
    }
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)

    captured_kwargs = {}
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    class SlowGuidanceProvider:
        async def generate_with_metadata(self, **kwargs):
            captured_kwargs.update(kwargs)
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: SlowGuidanceProvider(),
        heartbeat_seconds=0.01,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert entered.is_set() and cancelled.is_set()
    assert captured_kwargs.get("max_output_tokens") == 256
    assert result == str(MESSAGE_ID)
    assert db.finalized["terminal_state"] == "interrupted"
    assert db.finalized["termination_reason"] == "user_cancelled"
    assert "Verified result:" not in db.finalized["content"]
    assert db.finalized["content"] == ""


@pytest.mark.asyncio
async def test_math_guidance_lease_loss_prevents_finalization(monkeypatch):
    """H2 regression: Lease loss during math guidance aborts without finalizing."""
    db = _Database(lease_lost=True)
    snap = _snapshot()
    snap.normalized_mode = "Detailed Guidance"
    snap.prompt_plan[0].generation_config.generation_parameters.max_output_tokens = 512
    snap.prompt_plan[0].max_output_tokens = 512
    snap.solver_output = {
        "success": True,
        "problem_type": "solve_equation",
        "variable": "x",
        "result": ["2", "3"],
        "notes": [],
        "source_chunk_ids": [],
    }
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)

    captured_kwargs = {}
    entered = asyncio.Event()

    class SlowGuidanceProvider:
        async def generate_with_metadata(self, **kwargs):
            captured_kwargs.update(kwargs)
            entered.set()
            await asyncio.Event().wait()

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: SlowGuidanceProvider(),
        heartbeat_seconds=0.01,
    )

    result = await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert entered.is_set()
    assert captured_kwargs.get("max_output_tokens") == 512
    assert result is None
    assert db.finalized is None


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["document", "web_fallback"])
async def test_worker_rejects_empty_completed_output_for_document_and_web_fallback(monkeypatch, path):
    """L4 regression: Empty or whitespace-only STOP output cannot be persisted as completed."""
    db = _Database()
    snap = _snapshot()
    snap.generation_path = path
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)
    provider = _Provider([
        TextDelta("   \n\t "),
        GenerationTerminal(status=GenerationOutcome.COMPLETED, finish_reason="STOP", candidate_count=1),
    ])
    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: provider,
        heartbeat_seconds=60,
        token_counter=lambda text: 1,
    )

    await worker.run(GENERATION_ID, DISPATCH_TOKEN)

    assert db.finalized["terminal_state"] == "failed"
    assert db.finalized["termination_reason"] == "empty_output"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["Light Guidance", "Detailed Guidance"])
async def test_outer_cancellation_during_math_guidance_cancels_and_awaits_child_task(monkeypatch, mode):
    """M-2 regression: Outer CancelledError cancels and awaits generate_guidance child task before exit."""
    db = _Database()
    snap = _snapshot()
    snap.normalized_mode = mode
    snap.prompt_plan[0].generation_config.generation_parameters.max_output_tokens = 256
    snap.prompt_plan[0].max_output_tokens = 256
    snap.solver_output = {
        "success": True,
        "problem_type": "solve_equation",
        "variable": "x",
        "result": ["2", "3"],
        "notes": [],
        "source_chunk_ids": [],
    }
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)

    entered = asyncio.Event()
    child_cancelled = asyncio.Event()
    child_exited = asyncio.Event()

    class HangingGuidanceProvider:
        async def generate_with_metadata(self, **kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                child_cancelled.set()
                await asyncio.sleep(0)
                raise
            finally:
                child_exited.set()

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: HangingGuidanceProvider(),
        heartbeat_seconds=60.0,
    )

    worker_task = asyncio.create_task(worker.run(GENERATION_ID, DISPATCH_TOKEN))
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    worker_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await worker_task

    assert child_cancelled.is_set()
    assert child_exited.is_set()
    assert db.finalized is None


@pytest.mark.asyncio
async def test_outer_cancellation_during_consume_call_cancels_and_awaits_next_task(monkeypatch):
    """M-2 regression: Outer CancelledError during _consume_call cancels and awaits provider next_task."""
    db = _Database()
    snap = _snapshot()
    monkeypatch.setattr(worker_module, "verify_snapshot_for_execution", lambda *args: snap)

    waiting_for_next = asyncio.Event()
    stream_cancelled = asyncio.Event()
    stream_exited = asyncio.Event()

    class HangingStreamProvider:
        async def generate_events(self, prompt, system_instruction=None, max_output_tokens=512):
            yield TextDelta("Initial chunk ")
            waiting_for_next.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stream_cancelled.set()
                await asyncio.sleep(0)
                raise
            finally:
                stream_exited.set()

    worker = ChatGenerationWorker(
        session_factory=_session_factory(db),
        provider_factory=lambda _cfg: HangingStreamProvider(),
        heartbeat_seconds=60.0,
        token_counter=lambda text: max(1, len(text.split())),
    )

    worker_task = asyncio.create_task(worker.run(GENERATION_ID, DISPATCH_TOKEN))
    await asyncio.wait_for(waiting_for_next.wait(), timeout=2.0)
    worker_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await worker_task

    assert stream_cancelled.is_set()
    assert stream_exited.is_set()
    assert db.finalized is None
