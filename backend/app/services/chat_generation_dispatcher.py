"""C2.5 Dispatcher: atomically claim dispatch authority and spawn a Modal worker.

The dispatcher is the only code path that may move a generation from
``queued``/``accepted`` to ``dispatching`` and then to ``running``.

Design constraints
------------------
- Input is restricted to ``generation_id`` only; the dispatch token is obtained
  from the database RPC and never supplied by the caller.
- Modal spawn is attempted exactly once per claim.  On failure the dispatch is
  marked as failed via ``fail_chat_generation_dispatch`` and the generation
  reverts to ``queued`` for retry.
- ``record_chat_generation_modal_call`` persists the Modal call ID so that the
  recovery poller can correlate database state with active Modal executions.
- This module must never import RAGService, ConversationService, RetrievalService,
  TavilyProvider, or any pipeline that performs document retrieval.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import uuid
from typing import Any, Callable

from sqlalchemy import text

from app.db.session import service_role_session

logger = logging.getLogger(__name__)

# Maximum dispatch attempts before a generation is permanently failed.
MAX_DISPATCH_ATTEMPTS = 5
DEFAULT_MODAL_APP_NAME = "ai-tutor-api"
DEFAULT_MODAL_FUNCTION_NAME = "process_chat_generation"
# Must stay strictly shorter than the 30s dispatch lease in claim_chat_generation_dispatch.
DEFAULT_SPAWN_TIMEOUT_SECONDS = 20.0


class ChatGenerationDispatcher:
    """Manages claiming and dispatching chat generations to worker execution."""

    def __init__(
        self,
        *,
        session_factory: Callable[..., Any] = service_role_session,
        modal_spawner: Callable[[str, str], Any] | None = None,
        modal_app_name: str = DEFAULT_MODAL_APP_NAME,
        modal_function_name: str = DEFAULT_MODAL_FUNCTION_NAME,
        modal_environment: str | None = None,
        spawn_timeout_seconds: float = DEFAULT_SPAWN_TIMEOUT_SECONDS,
        max_attempts: int = MAX_DISPATCH_ATTEMPTS,
    ) -> None:
        self._session_factory = session_factory
        self._modal_spawner = modal_spawner
        self._modal_app_name = modal_app_name
        self._modal_function_name = modal_function_name
        env_override = os.getenv("MODAL_CHAT_GENERATION_ENVIRONMENT", "").strip() or None
        self._modal_environment = (
            modal_environment.strip() if isinstance(modal_environment, str) and modal_environment.strip()
            else env_override
        )
        self._spawn_timeout_seconds = max(1.0, float(spawn_timeout_seconds))
        self._max_attempts = max_attempts

    def _get_spawner(self) -> Callable[[str, str], Any]:
        if self._modal_spawner is not None:
            return self._modal_spawner
        import modal  # noqa: PLC0415

        if self._modal_environment is not None:
            modal_fn = modal.Function.from_name(
                self._modal_app_name,
                self._modal_function_name,
                environment_name=self._modal_environment,
            )
        else:
            modal_fn = modal.Function.from_name(
                self._modal_app_name,
                self._modal_function_name,
            )
        spawn = modal_fn.spawn
        aio_spawn = getattr(spawn, "aio", None)
        if callable(aio_spawn) and inspect.iscoroutinefunction(aio_spawn):
            return aio_spawn
        return spawn

    async def dispatch(self, generation_id: uuid.UUID) -> bool:
        """Claim dispatch authority and spawn the Modal worker.

        Returns True if the worker was spawned, False if the generation was not
        eligible (already dispatched, not in a queueable state, or no row found).
        Raises on database connection or unrecoverable system errors.
        """
        async with self._session_factory() as db:
            result = await db.execute(
                text(
                    "SELECT public.claim_chat_generation_dispatch("
                    "    :generation_id"
                    ") AS dispatch_token"
                ),
                {"generation_id": str(generation_id)},
            )
            row = result.mappings().fetchone()
            await db.commit()

        dispatch_token: uuid.UUID | None = row["dispatch_token"] if row else None
        if dispatch_token is None:
            logger.info(
                "chat_generation_dispatch_skipped generation_id=%s reason=not_eligible",
                generation_id,
            )
            return False

        logger.info(
            "chat_generation_dispatch_claimed generation_id=%s dispatch_token=%s",
            generation_id,
            dispatch_token,
        )

        # Resolve Modal worker and spawn; forward only identifiers, never prompt text or secrets.
        modal_call_id: str | None = None
        try:
            spawner = self._get_spawner()
            call = spawner(str(generation_id), str(dispatch_token))
            if inspect.isawaitable(call):
                call = await asyncio.wait_for(call, timeout=self._spawn_timeout_seconds)
            modal_call_id = getattr(call, "object_id", str(call))
            logger.info(
                "chat_generation_modal_spawned generation_id=%s modal_call_id=%s",
                generation_id,
                modal_call_id,
            )
        except TimeoutError:
            logger.warning(
                "chat_generation_modal_spawn_timeout generation_id=%s timeout_seconds=%.1f",
                generation_id,
                self._spawn_timeout_seconds,
            )
            await self._fail_dispatch(
                generation_id,
                dispatch_token,
                f"Modal worker spawn timed out after {self._spawn_timeout_seconds:.1f}s",
            )
            return False
        except Exception as exc:
            logger.warning(
                "chat_generation_modal_spawn_failed generation_id=%s category=%s",
                generation_id,
                type(exc).__name__,
            )
            await self._fail_dispatch(generation_id, dispatch_token, str(exc))
            return False

        # Record the Modal call ID so recovery can inspect live executions.
        recorded = await self._record_modal_call(generation_id, dispatch_token, modal_call_id)
        if not recorded:
            logger.warning(
                "chat_generation_modal_call_record_failed generation_id=%s modal_call_id=%s",
                generation_id,
                modal_call_id,
            )
            # Worker is already spawned; this is a soft metadata recording failure.

        return True

    async def _fail_dispatch(
        self,
        generation_id: uuid.UUID,
        dispatch_token: uuid.UUID,
        error: str,
    ) -> str:
        """Mark a failed dispatch attempt; requeues for retry until exhaustion."""
        try:
            async with self._session_factory() as db:
                result = await db.execute(
                    text(
                        "SELECT public.fail_chat_generation_dispatch("
                        "    :generation_id, :dispatch_token, :error, :max_attempts"
                        ") AS outcome"
                    ),
                    {
                        "generation_id": str(generation_id),
                        "dispatch_token": str(dispatch_token),
                        "error": error[:512],
                        "max_attempts": self._max_attempts,
                    },
                )
                row = result.mappings().fetchone()
                await db.commit()
            outcome: str = row["outcome"] if row else "unknown"
            logger.info(
                "chat_generation_dispatch_failed generation_id=%s outcome=%s",
                generation_id,
                outcome,
            )
            return outcome
        except Exception as exc:
            logger.error(
                "chat_generation_fail_dispatch_rpc_error generation_id=%s category=%s",
                generation_id,
                type(exc).__name__,
            )
            return "error"

    async def _record_modal_call(
        self,
        generation_id: uuid.UUID,
        dispatch_token: uuid.UUID,
        modal_call_id: str,
    ) -> bool:
        """Persist the Modal call ID for observability and recovery correlation."""
        try:
            async with self._session_factory() as db:
                result = await db.execute(
                    text(
                        "SELECT public.record_chat_generation_modal_call("
                        "    :generation_id, :dispatch_token, :modal_call_id"
                        ") AS recorded"
                    ),
                    {
                        "generation_id": str(generation_id),
                        "dispatch_token": str(dispatch_token),
                        "modal_call_id": modal_call_id[:256],
                    },
                )
                row = result.mappings().fetchone()
                await db.commit()
            return bool(row["recorded"]) if row else False
        except Exception as exc:
            logger.warning(
                "chat_generation_record_modal_call_error generation_id=%s category=%s",
                generation_id,
                type(exc).__name__,
            )
            return False


async def dispatch_generation(generation_id: uuid.UUID) -> bool:
    """Public convenience function for dispatching an accepted generation."""
    return await ChatGenerationDispatcher().dispatch(generation_id)
