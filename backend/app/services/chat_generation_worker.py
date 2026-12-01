"""Snapshot-only fenced worker for accepted chat generations."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy import text

from app.core.observability import request_id_context
from app.db.session import service_role_session
from app.llm.base import GenerationOutcome, GenerationTerminal, TextDelta
from app.llm.factory import get_llm_provider_for_generation
from app.rag.citation_service import CitationService
from app.rag.output_guard import guard_generated_output
from app.rag.prompt_builder import SourceEvidence
from app.services.chat_generation_context import (
    GenerationContextSnapshot,
    SnapshotPreparationError,
    verify_snapshot_for_execution,
)
from app.services.ingestion.chunker import StructureAwareChunker

logger = logging.getLogger(__name__)
_summary_logger = logging.getLogger("app.services.document_summary_service")
LEASE_SECONDS = 20
HEARTBEAT_SECONDS = 5
MAX_CHECKPOINT_CONTENT_CHARS = 1_000_000
# Local cl100k_base token counts can exceed Gemini SentencePiece counts by ~1.5-2.5x
# on Vietnamese diacritics, CJK/Unicode, and LaTeX math. Reserve generous headroom
# so only genuinely runaway provider streams are aborted before GenerationTerminal.
LOCAL_TOKEN_HEADROOM_MULTIPLIER = 3.0

_INTERRUPTED_ERROR_TYPES = frozenset({
    "LLMTimeoutError",
    "TimeoutError",
    "TimeoutException",
    "ReadTimeout",
    "ConnectTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "ConnectionError",
    "ConnectionResetError",
    "NetworkError",
    "RequestError",
    "ReadError",
    "WriteError",
    "ConnectError",
    "RemoteProtocolError",
})


@dataclass(frozen=True)
class WorkerIdentity:
    token: uuid.UUID
    epoch: int


@dataclass(frozen=True)
class WorkerSignal:
    cancellation_reason: str | None = None
    lease_lost: bool = False


class _WorkerStopped(Exception):
    def __init__(self, signal: WorkerSignal):
        self.signal = signal


@dataclass
class _CheckpointCounter:
    """Monotonic per-generation checkpoint sequence shared across all LLM calls."""

    sequence: int = 0

    def next(self) -> int:
        self.sequence += 1
        return self.sequence


class ChatGenerationWorker:
    """Run one generation using only its accepted immutable snapshot."""

    def __init__(
        self,
        *,
        session_factory: Callable[..., Any] = service_role_session,
        provider_factory: Callable[..., Any] = get_llm_provider_for_generation,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        token_counter: Callable[[str], int] | None = None,
        local_token_headroom_multiplier: float = LOCAL_TOKEN_HEADROOM_MULTIPLIER,
        max_output_chars: int = MAX_CHECKPOINT_CONTENT_CHARS,
    ) -> None:
        self._session_factory = session_factory
        self._provider_factory = provider_factory
        self._heartbeat_seconds = heartbeat_seconds
        self._count_tokens = token_counter or StructureAwareChunker().count_tokens
        self._local_token_headroom_multiplier = max(1.0, float(local_token_headroom_multiplier))
        self._max_output_chars = max(1, int(max_output_chars))

    def _local_token_guard_limit(self, max_output_tokens: int) -> int:
        return max(max_output_tokens, int(math.ceil(max_output_tokens * self._local_token_headroom_multiplier)))

    async def run(self, generation_id: uuid.UUID, dispatch_token: uuid.UUID) -> str | None:
        """Claim and execute; the only caller-supplied authority is the dispatch token."""
        claim = await self._claim(generation_id, dispatch_token)
        if claim is None or str(claim.get("state")) != "running":
            return None
        try:
            identity = WorkerIdentity(uuid.UUID(str(claim["worker_token"])), int(claim["worker_epoch"]))
        except (KeyError, TypeError, ValueError):
            logger.error("chat_generation_worker_claim_invalid")
            return None

        stop_event = asyncio.Event()
        signal_event = asyncio.Event()
        signal_box: list[WorkerSignal] = []
        heartbeat = asyncio.create_task(
            self._heartbeat_loop(generation_id, identity, stop_event, signal_event, signal_box)
        )
        terminal_state = "failed"
        reason = "provider_error"
        content = "The response could not be generated. Please try again."
        citations: list[dict[str, Any]] = []
        metadata: dict[str, Any] = {"worker": "snapshot_v2"}
        should_finalize = True
        snapshot: GenerationContextSnapshot | None = None
        try:
            snapshot_row = await self._read_snapshot(generation_id, identity)
            if snapshot_row is None:
                terminal_state, reason = "failed", "snapshot_unavailable"
            else:
                try:
                    snapshot = verify_snapshot_for_execution(
                        snapshot_row["snapshot_payload"],
                        str(snapshot_row["context_hash"]),
                        int(snapshot_row["snapshot_version"]),
                    )
                except (KeyError, TypeError, ValueError, SnapshotPreparationError):
                    terminal_state, reason = "failed", "invalid_snapshot"
                else:
                    solver_output = getattr(snapshot, "solver_output", None)
                    normalized_mode = getattr(snapshot, "normalized_mode", None)
                    if (
                        isinstance(solver_output, dict)
                        and solver_output.get("success") is True
                        and normalized_mode in ("Light Guidance", "Detailed Guidance")
                    ):
                        from app.rag.prompt_builder import ChatMode
                        from app.schemas.math_solver import MathSolverResult
                        from app.tools.math_presentation import generate_guidance

                        solver_res = MathSolverResult.model_validate(solver_output)
                        chat_mode = ChatMode.from_str(normalized_mode)
                        provider = self._provider_factory(snapshot.prompt_plan[0].generation_config)
                        assembled_stub = type(
                            "SnapshotAssembled",
                            (),
                            {
                                "prompt": snapshot.prompt_plan[0].prompt or "",
                                "system_instruction": snapshot.system_instruction,
                                "sources": _snapshot_sources(snapshot),
                            },
                        )()
                        if signal_event.is_set():
                            raise _WorkerStopped(signal_box[-1] if signal_box else WorkerSignal(lease_lost=True))
                        guidance_task = asyncio.create_task(
                            generate_guidance(
                                provider,
                                assembled_stub,
                                solver_res,
                                chat_mode,
                                snapshot.original_request,
                                max_output_tokens=snapshot.prompt_plan[0].max_output_tokens,
                            )
                        )
                        stop_task = asyncio.create_task(signal_event.wait())
                        try:
                            done, _ = await asyncio.wait(
                                {guidance_task, stop_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if stop_task in done and signal_event.is_set():
                                guidance_task.cancel()
                                await asyncio.gather(guidance_task, return_exceptions=True)
                                raise _WorkerStopped(signal_box[-1] if signal_box else WorkerSignal(lease_lost=True))
                            stop_task.cancel()
                            await asyncio.gather(stop_task, return_exceptions=True)
                            raw_text = guidance_task.result()
                        finally:
                            pending_tasks = [t for t in (guidance_task, stop_task) if not t.done()]
                            for task in pending_tasks:
                                task.cancel()
                            if pending_tasks:
                                await asyncio.gather(*pending_tasks, return_exceptions=True)
                        if signal_event.is_set():
                            raise _WorkerStopped(signal_box[-1] if signal_box else WorkerSignal(lease_lost=True))
                        terminal_state, reason = "completed", "generation_complete"
                        metadata.update({
                            "provider": snapshot.prompt_plan[0].generation_config.provider,
                            "model": snapshot.prompt_plan[0].generation_config.model,
                            "generation_config_version": snapshot.prompt_plan[0].generation_config.generation_config_version,
                            "finish_reason": "DETERMINISTIC",
                            "calls": 1,
                            "solver": {
                                "used": True,
                                "type": "math",
                                "operation": solver_res.problem_type,
                                "verified": True,
                            },
                        })
                    else:
                        raw_text, event_meta = await self._generate_snapshot(
                            snapshot, generation_id, identity, signal_event, signal_box,
                        )
                        terminal_state, reason = event_meta["state"], event_meta["reason"]
                        metadata.update(event_meta["metadata"])
                        if isinstance(solver_output, dict):
                            from app.schemas.math_solver import MathSolverResult
                            from app.tools.math_presentation import verified_final

                            solver_res = MathSolverResult.model_validate(solver_output)
                            metadata["solver"] = {
                                "used": bool(solver_res.problem_type is not None or solver_res.success),
                                "type": "math",
                                "operation": solver_res.problem_type,
                                "verified": bool(solver_res.success),
                            }
                            if not solver_res.success and raw_text:
                                raw_text = "Calculation verification was unavailable. " + raw_text
                            elif solver_res.success and terminal_state == "completed":
                                suffix = "\n\n" + verified_final(solver_res)
                                if solver_res.notes:
                                    suffix += "\n" + " ".join(solver_res.notes)
                                raw_text = raw_text + suffix
                    output_guarded = False
                    if terminal_state == "completed":
                        guarded, output_guarded = guard_generated_output(
                            raw_text,
                            snapshot.system_instruction,
                            _response_language(snapshot.original_request),
                        )
                        if output_guarded:
                            content = guarded
                        else:
                            sources = _snapshot_sources(snapshot)
                            citations_out, content = CitationService.extract_and_validate_citations(guarded, sources)
                            citations = [item.model_dump(mode="json") for item in citations_out]
                        if snapshot.generation_path == "web_fallback":
                            citations = []
                            metadata["web_sources"] = _safe_web_sources(snapshot.web_results)
                    elif terminal_state == "incomplete":
                        partial_text = raw_text.strip()
                        if partial_text:
                            guarded, output_guarded = guard_generated_output(
                                partial_text,
                                snapshot.system_instruction,
                                _response_language(snapshot.original_request),
                            )
                            if output_guarded:
                                content = guarded
                                citations = []
                            else:
                                sources = _snapshot_sources(snapshot)
                                citations_out, content = CitationService.extract_and_validate_citations(guarded, sources)
                                citations = [item.model_dump(mode="json") for item in citations_out]
                            if snapshot.generation_path == "web_fallback":
                                citations = []
                                metadata["web_sources"] = _safe_web_sources(snapshot.web_results)
                        else:
                            content = "The response was cut short. Please ask again for a shorter response."
                    elif terminal_state == "interrupted":
                        partial_text = raw_text.strip()
                        if partial_text:
                            guarded, output_guarded = guard_generated_output(
                                partial_text,
                                snapshot.system_instruction,
                                _response_language(snapshot.original_request),
                            )
                            if output_guarded:
                                content = guarded
                                citations = []
                            else:
                                sources = _snapshot_sources(snapshot)
                                citations_out, content = CitationService.extract_and_validate_citations(guarded, sources)
                                citations = [item.model_dump(mode="json") for item in citations_out]
                            if snapshot.generation_path == "web_fallback":
                                citations = []
                                metadata["web_sources"] = _safe_web_sources(snapshot.web_results)
                        else:
                            content = "The response was interrupted before completion. Please try again."
                    elif terminal_state == "blocked":
                        content = "The request could not be answered because the provider blocked the generated response."
                    else:
                        content = "The response could not be generated. Please try again."
                    if snapshot.generation_path == "whole_document_summary":
                        metadata["summary"] = {
                            "chunks_processed": len(snapshot.whole_document_source_chunks),
                            "input_coverage_complete": True,
                            "generation_complete": terminal_state == "completed",
                            "summary_returned": terminal_state == "completed" and not output_guarded,
                        }
        except _WorkerStopped as exc:
            should_finalize = not exc.signal.lease_lost
            if exc.signal.cancellation_reason:
                terminal_state, reason = "interrupted", _cancel_reason(exc.signal.cancellation_reason)
                content = ""
            else:
                terminal_state, reason = "interrupted", "worker_lease_lost"
                content = ""
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Exception details and generated text never enter the terminal record/log.
            err_name = type(exc).__name__
            logger.warning("chat_generation_worker_failed category=%s", err_name)
            metadata["error_type"] = (err_name if err_name.isidentifier() else "ProviderError")[:64]
            if err_name in _INTERRUPTED_ERROR_TYPES or isinstance(exc, (TimeoutError, ConnectionError)):
                terminal_state = "interrupted"
                reason = (
                    "provider_timeout"
                    if isinstance(exc, TimeoutError) or "Timeout" in err_name
                    else "network_interrupted"
                )
                content = "The response was interrupted before completion. Please try again."
            else:
                terminal_state, reason = "failed", "provider_error"
                content = "The response could not be generated. Please try again."
        finally:
            stop_event.set()
            await _stop_heartbeat(heartbeat)

        if not should_finalize:
            return None
        if snapshot is not None and snapshot.generation_path == "whole_document_summary":
            metadata.setdefault(
                "summary",
                {
                    "chunks_processed": len(snapshot.whole_document_source_chunks),
                    "input_coverage_complete": True,
                    "generation_complete": False,
                    "summary_returned": False,
                },
            )
        return await self._finalize(
            generation_id, identity, terminal_state, reason, content, citations, metadata,
        )

    async def _claim(self, generation_id: uuid.UUID, dispatch_token: uuid.UUID) -> dict[str, Any] | None:
        async with self._session_factory() as db:
            result = await db.execute(text(
                "SELECT * FROM public.claim_chat_generation_worker(:generation_id, :dispatch_token, :lease_seconds)"
            ), {"generation_id": generation_id, "dispatch_token": dispatch_token, "lease_seconds": LEASE_SECONDS})
            row = result.mappings().first()
            await db.commit()
            return dict(row) if row else None

    async def _read_snapshot(self, generation_id: uuid.UUID, identity: WorkerIdentity) -> dict[str, Any] | None:
        async with self._session_factory() as db:
            result = await db.execute(text(
                "SELECT * FROM public.read_chat_generation_context_snapshot(:generation_id, :worker_token, :worker_epoch)"
            ), {"generation_id": generation_id, "worker_token": identity.token, "worker_epoch": identity.epoch})
            row = result.mappings().first()
            return dict(row) if row else None

    async def _heartbeat_loop(
        self, generation_id: uuid.UUID, identity: WorkerIdentity,
        stop_event: asyncio.Event, signal_event: asyncio.Event, signal_box: list[WorkerSignal],
    ) -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._heartbeat_seconds)
                return
            except asyncio.TimeoutError:
                pass
            try:
                async with self._session_factory() as db:
                    result = await db.execute(text(
                        "SELECT * FROM public.heartbeat_chat_generation_worker_status(:generation_id, :worker_token, :worker_epoch, :lease_seconds)"
                    ), {"generation_id": generation_id, "worker_token": identity.token,
                        "worker_epoch": identity.epoch, "lease_seconds": LEASE_SECONDS})
                    row = result.mappings().first()
                    await db.commit()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("chat_generation_worker_heartbeat_failed category=%s", type(exc).__name__)
                signal_box.append(WorkerSignal(lease_lost=True))
                signal_event.set()
                return
            if not row:
                signal_box.append(WorkerSignal(lease_lost=True))
                signal_event.set()
                return
            state = str(row.get("state") or "")
            if state == "cancel_requested":
                signal_box.append(WorkerSignal(cancellation_reason=str(row.get("cancellation_reason") or "user_requested")))
                signal_event.set()
                return
            if state != "running":
                signal_box.append(WorkerSignal(lease_lost=True))
                signal_event.set()
                return

    async def _generate_snapshot(
        self, snapshot: GenerationContextSnapshot, generation_id: uuid.UUID, identity: WorkerIdentity,
        signal_event: asyncio.Event, signal_box: list[WorkerSignal],
    ) -> tuple[str, dict[str, Any]]:
        plan = snapshot.prompt_plan
        raw_parts: list[str] = []
        usage_snapshots: list[dict[str, int | None]] = []
        last_terminal: GenerationTerminal | None = None
        all_calls_completed = True
        outcome_state, outcome_reason = "completed", "generation_complete"
        summary_segments: list[Any] = []
        checkpoint_counter = _CheckpointCounter()

        for index, call in enumerate(plan):
            prompt = call.prompt
            if snapshot.generation_path == "whole_document_summary":
                from app.services.document_summary_service import DocumentSummaryService, _SummarySegment
                summary_plan = snapshot.whole_document_summary_plan or {}
                doc = type("SnapshotDocument", (), {"original_filename": summary_plan["document_name"]})()
                sources = [item.model_dump(mode="json") for item in snapshot.whole_document_source_chunks]
                if call.stage == "direct" or call.stage.startswith("map_"):
                    prompt = DocumentSummaryService.reconstruct_document_prompt(
                        str(summary_plan["query"]), str(summary_plan["document_name"]), sources,
                        call.source_indices, int(call.group_index or 1), final=call.stage == "direct",
                    )
                else:
                    prompt = DocumentSummaryService._reduce_prompt(
                        str(summary_plan["query"]), doc, summary_segments,
                        final=call.stage == "reduce_final",
                    )
            if not prompt:
                raise ValueError("Snapshot prompt call has no executable prompt")
            provider = self._provider_factory(call.generation_config)
            call_text, terminal, usage = await self._consume_call(
                provider, prompt, snapshot.system_instruction, call.max_output_tokens,
                generation_id, identity, signal_event, signal_box, checkpoint_counter,
            )
            usage_snapshots.append(usage)
            last_terminal = terminal
            if terminal.status == GenerationOutcome.COMPLETED:
                if not call_text.strip():
                    if snapshot.generation_path == "whole_document_summary":
                        summary_plan = snapshot.whole_document_summary_plan or {}
                        _log_summary_stage_diagnostic(
                            "document_summary_generation_empty",
                            document_id=str(summary_plan.get("document_id") or ""),
                            stage="map" if call.stage.startswith("map_") else call.stage,
                            model=call.generation_config.model,
                            estimated_input_tokens=call.estimated_input_tokens,
                            max_output_tokens=call.max_output_tokens,
                            terminal=terminal,
                            usage=usage,
                            response_received=True,
                        )
                        outcome_state, outcome_reason = "failed", "empty_summary_output"
                    else:
                        outcome_state, outcome_reason = "failed", "empty_output"
                    all_calls_completed = False
                    break
                if snapshot.generation_path == "whole_document_summary" and call.stage.startswith("map_"):
                    from app.services.document_summary_service import _SummarySegment
                    summary_segments.append(_SummarySegment(
                        content=call_text, source_indices=tuple(call.source_indices),
                    ))
                elif snapshot.generation_path == "whole_document_summary" and call.stage == "direct":
                    raw_parts = [call_text]
                elif call.stage.startswith("reduce_"):
                    # Summary plans contain map calls only; reductions are rebuilt below.
                    summary_segments.append(_SummarySegment(content=call_text, source_indices=tuple(
                        sorted({source for segment in summary_segments for source in segment.source_indices})
                    )))
                else:
                    raw_parts.append(call_text)
                continue
            all_calls_completed = False
            outcome_state, outcome_reason = _terminal_result(terminal)
            if snapshot.generation_path == "whole_document_summary":
                summary_plan = snapshot.whole_document_summary_plan or {}
                _log_summary_stage_diagnostic(
                    "document_summary_generation_incomplete",
                    document_id=str(summary_plan.get("document_id") or ""),
                    stage="map" if call.stage.startswith("map_") else call.stage,
                    model=call.generation_config.model,
                    estimated_input_tokens=call.estimated_input_tokens,
                    max_output_tokens=call.max_output_tokens,
                    terminal=terminal,
                    usage=usage,
                    response_received=(
                        terminal.status != GenerationOutcome.FAILED
                        or terminal.finish_reason is not None
                        or terminal.candidate_count is not None
                        or bool(call_text)
                    ),
                )
            is_intermediate_summary = (
                snapshot.generation_path == "whole_document_summary"
                and call.stage not in ("direct", "reduce_final")
            )
            if outcome_state in ("incomplete", "interrupted") and not is_intermediate_summary and call_text:
                raw_parts.append(call_text)
            break

        if snapshot.generation_path == "whole_document_summary" and all_calls_completed and len(summary_segments) > 1:
            # Dynamic reduction uses the captured summary budgets and reconstructed prompts.
            from app.services.document_summary_service import DocumentSummaryService, _SummarySegment
            summary_plan = snapshot.whole_document_summary_plan or {}
            doc = type("SnapshotDocument", (), {"original_filename": summary_plan["document_name"]})()
            segments = summary_segments
            input_budget = int(summary_plan["input_budget_tokens"])
            reduction_calls = 0
            while DocumentSummaryService._prompt_token_count(
                DocumentSummaryService._reduce_prompt(str(summary_plan["query"]), doc, segments, final=True),
                snapshot.system_instruction,
            ) > input_budget:
                groups = DocumentSummaryService._pack_segments(
                    segments, str(summary_plan["query"]), doc, snapshot.system_instruction, input_budget,
                )
                if len(groups) >= len(segments):
                    raise ValueError("Captured summary reduction plan cannot fit input budget")
                reduced = []
                for group in groups:
                    prompt = DocumentSummaryService._reduce_prompt(
                        str(summary_plan["query"]), doc, group, final=False,
                    )
                    text_value, terminal, usage = await self._consume_call(
                        self._provider_factory(plan[0].generation_config), prompt,
                        snapshot.system_instruction, int(summary_plan["map_output_tokens"]),
                        generation_id, identity, signal_event, signal_box, checkpoint_counter,
                    )
                    usage_snapshots.append(usage)
                    last_terminal = terminal
                    if terminal.status != GenerationOutcome.COMPLETED:
                        _log_summary_stage_diagnostic(
                            "document_summary_generation_incomplete",
                            document_id=str(summary_plan.get("document_id") or ""),
                            stage="reduce_intermediate",
                            model=plan[0].generation_config.model,
                            estimated_input_tokens=DocumentSummaryService._prompt_token_count(
                                prompt, snapshot.system_instruction,
                            ),
                            max_output_tokens=int(summary_plan["map_output_tokens"]),
                            terminal=terminal,
                            usage=usage,
                            response_received=(
                                terminal.status != GenerationOutcome.FAILED
                                or terminal.finish_reason is not None
                                or terminal.candidate_count is not None
                                or bool(text_value)
                            ),
                        )
                        all_calls_completed = False
                        outcome_state, outcome_reason = _terminal_result(terminal)
                        break
                    if not text_value.strip():
                        _log_summary_stage_diagnostic(
                            "document_summary_generation_empty",
                            document_id=str(summary_plan.get("document_id") or ""),
                            stage="reduce_intermediate",
                            model=plan[0].generation_config.model,
                            estimated_input_tokens=DocumentSummaryService._prompt_token_count(
                                prompt, snapshot.system_instruction,
                            ),
                            max_output_tokens=int(summary_plan["map_output_tokens"]),
                            terminal=terminal,
                            usage=usage,
                            response_received=True,
                        )
                        all_calls_completed = False
                        outcome_state, outcome_reason = "failed", "empty_summary_output"
                        break
                    reduced.append(_SummarySegment(
                        content=text_value,
                        source_indices=tuple(sorted({source for segment in group for source in segment.source_indices})),
                    ))
                if not all_calls_completed:
                    break
                segments = reduced
                reduction_calls += 1
                if reduction_calls > 8:
                    raise ValueError("Summary reduction exceeded bounded levels")
            if all_calls_completed:
                final_prompt = DocumentSummaryService._reduce_prompt(
                    str(summary_plan["query"]), doc, segments, final=True,
                )
                final_text, terminal, usage = await self._consume_call(
                    self._provider_factory(plan[0].generation_config), final_prompt,
                    snapshot.system_instruction, int(summary_plan["final_output_tokens"]),
                    generation_id, identity, signal_event, signal_box, checkpoint_counter,
                )
                usage_snapshots.append(usage)
                last_terminal = terminal
                if terminal.status != GenerationOutcome.COMPLETED:
                    _log_summary_stage_diagnostic(
                        "document_summary_generation_incomplete",
                        document_id=str(summary_plan.get("document_id") or ""),
                        stage="reduce_final",
                        model=plan[0].generation_config.model,
                        estimated_input_tokens=DocumentSummaryService._prompt_token_count(
                            final_prompt, snapshot.system_instruction,
                        ),
                        max_output_tokens=int(summary_plan["final_output_tokens"]),
                        terminal=terminal,
                        usage=usage,
                        response_received=(
                            terminal.status != GenerationOutcome.FAILED
                            or terminal.finish_reason is not None
                            or terminal.candidate_count is not None
                            or bool(final_text)
                        ),
                    )
                    all_calls_completed = False
                    outcome_state, outcome_reason = _terminal_result(terminal)
                    if outcome_state in ("incomplete", "interrupted") and final_text:
                        raw_parts = [final_text]
                elif not final_text.strip():
                    _log_summary_stage_diagnostic(
                        "document_summary_generation_empty",
                        document_id=str(summary_plan.get("document_id") or ""),
                        stage="reduce_final",
                        model=plan[0].generation_config.model,
                        estimated_input_tokens=DocumentSummaryService._prompt_token_count(
                            final_prompt, snapshot.system_instruction,
                        ),
                        max_output_tokens=int(summary_plan["final_output_tokens"]),
                        terminal=terminal,
                        usage=usage,
                        response_received=True,
                    )
                    all_calls_completed = False
                    outcome_state, outcome_reason = "failed", "empty_summary_output"
                else:
                    raw_parts = [final_text]

        raw_text = "".join(raw_parts)
        latest_usage = usage_snapshots[-1] if usage_snapshots else {}
        metadata: dict[str, Any] = {
            "provider": plan[0].generation_config.provider,
            "model": plan[0].generation_config.model,
            "generation_config_version": plan[0].generation_config.generation_config_version,
            "usage": latest_usage,
            "calls": len(usage_snapshots),
        }
        if last_terminal is not None:
            metadata.update(_safe_terminal_metadata(last_terminal, latest_usage))
        output_cap = (
            int(snapshot.whole_document_summary_plan["final_output_tokens"])
            if snapshot.generation_path == "whole_document_summary" and snapshot.whole_document_summary_plan
            else max(call.max_output_tokens for call in plan)
        )
        if all_calls_completed:
            provider_output_tokens = latest_usage.get("output_tokens")
            if isinstance(provider_output_tokens, int) and provider_output_tokens > output_cap:
                return "", {"state": "failed", "reason": "output_limit_exceeded", "metadata": metadata}
            if (
                len(raw_text) > self._max_output_chars
                or (
                    not isinstance(provider_output_tokens, int)
                    and self._count_tokens(raw_text) > self._local_token_guard_limit(output_cap)
                )
            ):
                return "", {"state": "failed", "reason": "output_limit_exceeded", "metadata": metadata}
        return raw_text, {"state": outcome_state, "reason": outcome_reason, "metadata": metadata}

    async def _consume_call(
        self, provider: Any, prompt: str, system_instruction: str, max_output_tokens: int,
        generation_id: uuid.UUID, identity: WorkerIdentity, signal_event: asyncio.Event,
        signal_box: list[WorkerSignal],
        checkpoint_counter: _CheckpointCounter | None = None,
    ) -> tuple[str, GenerationTerminal, dict[str, int | None]]:
        parts: list[str] = []
        counter = checkpoint_counter if checkpoint_counter is not None else _CheckpointCounter()
        local_token_limit = self._local_token_guard_limit(max_output_tokens)
        terminal: GenerationTerminal | None = None
        usage: dict[str, int | None] = {}
        stream = provider.generate_events(
            prompt=prompt, system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
        )
        iterator = stream.__aiter__()
        try:
            while True:
                next_task = asyncio.create_task(anext(iterator))
                stop_task = asyncio.create_task(signal_event.wait())
                try:
                    done, _ = await asyncio.wait({next_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
                    if stop_task in done and signal_event.is_set():
                        next_task.cancel()
                        await asyncio.gather(next_task, return_exceptions=True)
                        signal = signal_box[-1] if signal_box else WorkerSignal(lease_lost=True)
                        raise _WorkerStopped(signal)
                    stop_task.cancel()
                    await asyncio.gather(stop_task, return_exceptions=True)
                    try:
                        event = next_task.result()
                    except StopAsyncIteration:
                        break
                finally:
                    pending_tasks = [t for t in (next_task, stop_task) if not t.done()]
                    for task in pending_tasks:
                        task.cancel()
                    if pending_tasks:
                        await asyncio.gather(*pending_tasks, return_exceptions=True)
                if isinstance(event, TextDelta):
                    if terminal is not None:
                        raise ValueError("Provider emitted text after terminal event")
                    parts.append(event.text)
                    value = "".join(parts)
                    if len(value) > self._max_output_chars or self._count_tokens(value) > local_token_limit:
                        raise ValueError("Provider output exceeded runaway safety limit")
                    seq = counter.next()
                    ok = await self._checkpoint(generation_id, identity, seq, event.text, value)
                    if not ok:
                        stop_signal = await self._resolve_stopped(generation_id, identity)
                        if stop_signal is None:
                            raise RuntimeError("Checkpoint write rejected while worker lease was still valid")
                        raise _WorkerStopped(stop_signal)
                elif isinstance(event, GenerationTerminal):
                    if terminal is not None:
                        raise ValueError("Provider emitted multiple terminal events")
                    terminal = event
                    if event.usage is not None:
                        usage = _safe_usage(event.usage)
                else:
                    raise ValueError("Provider emitted an unsupported generation event")
        finally:
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()
        if terminal is None:
            terminal = GenerationTerminal(status=GenerationOutcome.UNVERIFIED)
        return "".join(parts), terminal, usage

    async def _checkpoint(
        self, generation_id: uuid.UUID, identity: WorkerIdentity, sequence: int,
        delta: str, partial: str,
    ) -> bool:
        async with self._session_factory() as db:
            result = await db.execute(text(
                "SELECT public.checkpoint_chat_generation(:generation_id, :worker_token, :worker_epoch, :checkpoint_seq, :checkpoint_delta, :partial_content, :safe_partial_content)"
            ), {"generation_id": generation_id, "worker_token": identity.token,
                "worker_epoch": identity.epoch, "checkpoint_seq": sequence,
                "checkpoint_delta": delta, "partial_content": partial, "safe_partial_content": ""})
            ok = bool(result.scalar())
            await db.commit()
            return ok

    async def _resolve_stopped(self, generation_id: uuid.UUID, identity: WorkerIdentity) -> WorkerSignal | None:
        async with self._session_factory() as db:
            result = await db.execute(text(
                "SELECT * FROM public.heartbeat_chat_generation_worker_status(:generation_id, :worker_token, :worker_epoch, :lease_seconds)"
            ), {"generation_id": generation_id, "worker_token": identity.token,
                "worker_epoch": identity.epoch, "lease_seconds": LEASE_SECONDS})
            row = result.mappings().first()
            await db.commit()
        if not row:
            return WorkerSignal(lease_lost=True)
        state = str(row.get("state") or "")
        if state == "cancel_requested":
            return WorkerSignal(cancellation_reason=str(row.get("cancellation_reason") or "user_requested"))
        if state == "running":
            return None
        return WorkerSignal(lease_lost=True)

    async def _finalize(
        self, generation_id: uuid.UUID, identity: WorkerIdentity, state: str, reason: str,
        content: str, citations: list[dict[str, Any]], metadata: dict[str, Any],
    ) -> str | None:
        async with self._session_factory() as db:
            result = await db.execute(text(
                "SELECT public.finalize_chat_generation_worker(:generation_id, :worker_token, :worker_epoch, :terminal_state, :termination_reason, :content, CAST(:citations AS jsonb), CAST(:metadata AS jsonb))"
            ), {"generation_id": generation_id, "worker_token": identity.token,
                "worker_epoch": identity.epoch, "terminal_state": state,
                "termination_reason": reason[:64], "content": content,
                "citations": json.dumps(citations), "metadata": json.dumps(metadata)})
            message_id = result.scalar()
            await db.commit()
            return str(message_id) if message_id else None


async def _stop_heartbeat(task: asyncio.Task[Any]) -> None:
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


def _terminal_result(terminal: GenerationTerminal) -> tuple[str, str]:
    if terminal.status == GenerationOutcome.FAILED and terminal.error_type in _INTERRUPTED_ERROR_TYPES:
        reason = "provider_timeout" if "Timeout" in (terminal.error_type or "") else "network_interrupted"
        return ("interrupted", reason)
    return {
        GenerationOutcome.BLOCKED: ("blocked", "provider_blocked"),
        GenerationOutcome.INCOMPLETE: ("incomplete", "max_tokens"),
        GenerationOutcome.UNVERIFIED: ("unverified", "finish_unverified"),
        GenerationOutcome.FAILED: ("failed", "provider_error"),
        GenerationOutcome.COMPLETED: ("completed", "generation_complete"),
    }[terminal.status]


def _safe_terminal_metadata(
    terminal: GenerationTerminal,
    usage: dict[str, int | None],
) -> dict[str, Any]:
    """Extract allowlisted operational metadata from a GenerationTerminal."""
    meta: dict[str, Any] = {}
    if isinstance(terminal.finish_reason, str) and terminal.finish_reason.strip():
        meta["finish_reason"] = terminal.finish_reason.strip()[:64]
    if type(terminal.candidate_count) is int and terminal.candidate_count >= 0:
        meta["candidate_count"] = terminal.candidate_count
    if isinstance(terminal.model_version, str) and terminal.model_version.strip():
        meta["model_version"] = terminal.model_version.strip()[:128]
    if isinstance(terminal.response_id, str) and terminal.response_id.strip():
        meta["response_id"] = terminal.response_id.strip()[:128]
    if isinstance(terminal.error_type, str) and terminal.error_type.isidentifier():
        meta["error_type"] = terminal.error_type[:64]
    if type(terminal.error_code) is int and 100 <= terminal.error_code <= 599:
        meta["error_code"] = terminal.error_code
    token_field_map = (
        ("input_tokens", "prompt_token_count"),
        ("output_tokens", "candidates_token_count"),
        ("thoughts_tokens", "thoughts_token_count"),
        ("total_tokens", "total_token_count"),
    )
    for src_key, dst_key in token_field_map:
        val = usage.get(src_key)
        if type(val) is int and val >= 0:
            meta[dst_key] = val
    return meta


def _log_summary_stage_diagnostic(
    event_name: str,
    *,
    document_id: str,
    stage: str,
    model: str,
    estimated_input_tokens: int | None,
    max_output_tokens: int,
    terminal: GenerationTerminal,
    usage: dict[str, int | None],
    response_received: bool,
) -> None:
    """Log safe structured whole-document summary stage diagnostics without content or secrets."""
    payload = {
        "request_id": str(request_id_context.get() or "-"),
        "document_id": document_id,
        "operation": "whole_document_summary",
        "stage": stage,
        "model": model,
        "estimated_input_tokens": estimated_input_tokens,
        "max_output_tokens": max_output_tokens,
        "candidate_count": terminal.candidate_count,
        "finish_reason": terminal.finish_reason,
        "completed": terminal.status == GenerationOutcome.COMPLETED,
        "actual_input_tokens": usage.get("input_tokens"),
        "actual_output_tokens": usage.get("output_tokens"),
        "actual_total_tokens": usage.get("total_tokens"),
        "response_received": response_received,
    }
    _summary_logger.warning("%s %s", event_name, json.dumps(payload))


def _safe_usage(usage: Any) -> dict[str, int | None]:
    """Keep only bounded-shape, non-negative integer usage metadata."""
    result: dict[str, int | None] = {}
    for name in ("input_tokens", "output_tokens", "total_tokens", "thoughts_tokens"):
        value = getattr(usage, name, None)
        result[name] = value if type(value) is int and value >= 0 else None
    return result


def _snapshot_sources(snapshot: GenerationContextSnapshot) -> list[SourceEvidence]:
    records = snapshot.whole_document_source_chunks or snapshot.evidence
    return [SourceEvidence(
        source_index=item.source_index, document_id=item.document_id,
        document_name=item.document_name, chunk_id=item.chunk_id,
        page_start=item.page_start, page_end=item.page_end, content=item.content,
    ) for item in records]


def _safe_web_sources(results: list[dict[str, Any]]) -> list[dict[str, str]]:
    from app.rag.citation_service import WebCitation

    safe: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.strip() or url in seen_urls:
            continue
        seen_urls.add(url)
        raw = {
            "title": str(item.get("title") or "")[:300],
            "url": url[:2000],
            "snippet": str(item.get("snippet") if item.get("snippet") is not None else item.get("content") or "")[:1000],
        }
        safe.append(WebCitation.from_raw(raw).to_dict())
    return safe


def _response_language(request: str) -> str | None:
    from app.services.rag_service import detect_response_language
    return detect_response_language(request)


def _cancel_reason(reason: str) -> str:
    return "client_disconnected" if "disconnect" in reason else "user_cancelled"


async def run_chat_generation(generation_id: uuid.UUID, dispatch_token: uuid.UUID) -> str | None:
    """Public worker contract: identifiers only; never accept prompt or worker identity."""
    return await ChatGenerationWorker().run(generation_id, dispatch_token)
