"""C1 durable generation schema and RPC integration tests.

The live-database test is opt-in and refuses to run without the same explicit
disposable-target confirmations as the existing RLS integration suite.
"""
import asyncio
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from tests.test_rls_context import _validate_rls_test_target


MIGRATIONS = (
    "20261121140000_add_chat_generation_run_lifecycle.sql",
    "20261122150000_harden_chat_generation_worker_fencing.sql",
    "20261122170000_add_immutable_chat_generation_context_snapshots.sql",
    "20261123120000_restrict_chat_generation_acceptance_and_add_worker_status.sql",
    "20261124120000_version_immutable_generation_configuration.sql",
    "20261125120000_add_get_due_queued_chat_generations.sql",
    "20261126120000_add_atomic_direct_chat_reply_rpc.sql",
    "20261127120000_harden_c2_production_rpc_grants.sql",
    "20261206150000_harden_chat_generation_integrity_trigger.sql",
)


def _generation_snapshot(content: str, mode: str = "Detailed Guidance") -> dict:
    return {
        "original_request": content,
        "normalized_mode": mode,
        "workspace_id": None,
        "selected_document_ids": [],
        "history": [],
        "resolved_document_references": {},
        "generation_path": "document",
        "system_instruction": "Captured system instruction",
        "snapshot_schema_version": 2,
        "prompt_plan": [{
            "stage": "final", "prompt": "Captured prompt",
            "source_indices": [], "group_index": None, "estimated_input_tokens": None,
            "generation_config": {
                "generation_config_version": 1,
                "provider": "gemini",
                "model": "gemini-test-model",
                "thinking_level": "medium",
                "generation_parameters": {"max_output_tokens": 8192},
            },
        }],
        "evidence": [],
        "routing_decisions": {},
        "citation_sources": [],
        "web_results": [],
        "solver_output": None,
        "whole_document_source_chunks": [],
        "whole_document_summary_plan": None,
    }


def test_worker_generation_snapshot_fixture_is_valid_and_hash_stable():
    from app.services.chat_generation_context import canonical_json_bytes, verify_snapshot_for_execution

    payload = _generation_snapshot("worker snapshot fixture validation")
    canonical = canonical_json_bytes(payload)
    snapshot = verify_snapshot_for_execution(payload, hashlib.sha256(canonical).hexdigest(), 2)

    assert len(snapshot.prompt_plan) == 1
    assert snapshot.prompt_plan[0].prompt == "Captured prompt"
    assert snapshot.prompt_plan[0].generation_config.provider == "gemini"
    assert snapshot.prompt_plan[0].generation_config.model == "gemini-test-model"
    assert snapshot.prompt_plan[0].max_output_tokens == 8192


async def _as_role(connection, role: str, user_id: uuid.UUID | None = None) -> None:
    await connection.exec_driver_sql(f"SET LOCAL ROLE {role}")
    claims = {
        "role": role,
        "aud": "service_role" if role == "service_role" else role,
    }
    if user_id is not None:
        claims["sub"] = str(user_id)
    await connection.execute(
        text("SELECT set_config('request.jwt.claim.sub', :uid, true)"),
        {"uid": str(user_id) if user_id is not None else ""},
    )
    await connection.execute(
        text("SELECT set_config('request.jwt.claims', :claims, true)"),
        {"claims": json.dumps(claims)},
    )


async def _create_generation(connection, schema: str, *, generation_id, conversation_id,
                             user_id, content="question"):
    prior_context = (await connection.execute(text("""
        SELECT current_setting('role', true),
               current_setting('request.jwt.claim.sub', true),
               current_setting('request.jwt.claims', true)
    """))).one()
    version = await connection.scalar(text(
        f'SELECT conversation_version FROM "{schema}".conversations WHERE id=:id'
    ), {"id": conversation_id})
    snapshot = _generation_snapshot(content)
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    request = {
        "content": content, "mode": "Detailed Guidance", "workspace_id": None,
        "document_id": None, "active_document_id": None,
    }
    canonical_request = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    await _as_role(connection, "service_role", user_id)
    result = (await connection.execute(text(f"""
        SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
            :generation_id, :conversation_id, :user_id, :expected_version,
            :fingerprint, :content, :mode, NULL, NULL, NULL, 2::smallint,
            CAST(:snapshot AS jsonb), :context_hash, :canonical_snapshot, :canonical_request
        )
    """), {
        "generation_id": generation_id,
        "conversation_id": conversation_id,
        "user_id": user_id,
        "expected_version": version,
        "fingerprint": hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        "content": content,
        "mode": "Detailed Guidance",
        "snapshot": canonical,
        "canonical_snapshot": canonical,
        "canonical_request": canonical_request,
        "context_hash": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    })).one()
    prior_role = prior_context[0]
    if prior_role in (None, "", "none"):
        await connection.exec_driver_sql("SET LOCAL ROLE NONE")
    else:
        assert prior_role in {"authenticated", "service_role", "anon"}
        await connection.exec_driver_sql(f"SET LOCAL ROLE {prior_role}")
    await connection.execute(text("SELECT set_config('request.jwt.claim.sub', :value, true)"),
                             {"value": prior_context[1] or ""})
    await connection.execute(text("SELECT set_config('request.jwt.claims', :value, true)"),
                             {"value": prior_context[2] or ""})
    return result


async def _insert_conversation(connection, schema: str, conversation_id, user_id, workspace_id=None) -> None:
    await connection.execute(
        text(f'INSERT INTO "{schema}".conversations (id, user_id, workspace_id) VALUES (:id, :uid, :wid)'),
        {"id": conversation_id, "uid": user_id, "wid": workspace_id},
    )


def _assert_active_generation_conflict(error: DBAPIError) -> None:
    assert error.orig.sqlstate == "PZ001"
    assert error.orig.__cause__.message == "ACTIVE_GENERATION_EXISTS"


async def _wait_for_lock_waiter(engine, application_name: str, timeout: float = 5.0,
                               task: asyncio.Task | None = None) -> None:
    """Wait until the named test connection is demonstrably blocked on a DB lock."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if task is not None and task.done():
            result = task.result()  # Propagate the RPC error instead of masking it as a lock timeout.
            raise AssertionError(f"database RPC completed before acquiring the expected lock: {result!r}")
        async with engine.connect() as monitor:
            row = (await monitor.execute(text("""
                SELECT wait_event_type, cardinality(pg_blocking_pids(pid))
                  FROM pg_stat_activity WHERE application_name=:name
            """), {"name": application_name})).first()
        if row is not None and row[0] == "Lock" and row[1] > 0:
            return
        await asyncio.sleep(0.02)
    if task is not None and task.done():
        result = task.result()
        raise AssertionError(f"database RPC completed before acquiring the expected lock: {result!r}")
    raise AssertionError(f"database RPC did not block on the generation row lock: {application_name}")


@pytest.mark.asyncio
async def test_lock_wait_helper_surfaces_competing_rpc_errors():
    async def fail_rpc():
        raise RuntimeError("underlying RPC failure")

    task = asyncio.create_task(fail_rpc())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="underlying RPC failure"):
        await _wait_for_lock_waiter(None, "test-rpc", task=task)


async def _create_claimed_generation(engine, schema: str, owner: uuid.UUID):
    generation_id = uuid.uuid4()
    conversation_id = uuid.uuid4()
    async with engine.begin() as connection:
        await _insert_conversation(connection, schema, conversation_id, owner)
    async with engine.begin() as connection:
        await _as_role(connection, "authenticated", owner)
        await _create_generation(connection, schema, generation_id=generation_id,
            conversation_id=conversation_id, user_id=owner)
    async with engine.begin() as connection:
        await _as_role(connection, "service_role")
        dispatch_token = await connection.scalar(text(
            f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
        ), {"id": generation_id})
        claim = (await connection.execute(text(
            f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
        ), {"id": generation_id, "dispatch": dispatch_token})).one()
    return generation_id, claim


async def _start_competing_rpc(engine, application_name: str, sql: str, params: dict,
                               role: str = "service_role", user_id=None,
                               task_registry: set[asyncio.Task] | None = None):
    started = asyncio.Event()

    async def run():
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                await _as_role(connection, role, user_id)
                await connection.execute(text("SELECT set_config('application_name', :name, true)"),
                                         {"name": application_name})
                started.set()
                row = (await connection.execute(text(sql), params)).first()
                if row is None:
                    result = None
                elif len(row) == 1:
                    result = row[0]
                else:
                    result = tuple(row)
                await transaction.commit()
                return result
            except BaseException:
                await transaction.rollback()
                raise

    task = asyncio.create_task(run())
    if task_registry is not None:
        task_registry.add(task)
    await started.wait()
    try:
        await _wait_for_lock_waiter(engine, application_name, task=task)
    except BaseException:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
    return task


class _IsolatedWorkerSession:
    """Run the worker's real RPC calls against its temporary test schema."""

    def __init__(self, engine, schema: str, observed_checkpoints: list[dict],
                 observed_statements: list[str], observed_snapshot_identities: list[tuple]):
        self.engine = engine
        self.schema = schema
        self.observed_checkpoints = observed_checkpoints
        self.observed_statements = observed_statements
        self.observed_snapshot_identities = observed_snapshot_identities
        self.connection = None
        self.transaction = None

    async def __aenter__(self):
        self.connection = await self.engine.connect()
        self.transaction = await self.connection.begin()
        await _as_role(self.connection, "service_role")
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        try:
            if self.transaction is not None and self.transaction.is_active:
                await self.transaction.rollback()
        finally:
            await self.connection.close()

    async def execute(self, statement, params):
        import re

        sql = str(statement)
        sql = re.sub(
            r"\bpublic\.(claim_chat_generation_worker|read_chat_generation_context_snapshot|"
            r"heartbeat_chat_generation_worker_status|checkpoint_chat_generation|"
            r"finalize_chat_generation_worker)\b",
            lambda match: f'"{self.schema}".{match.group(1)}',
            sql,
        )
        self.observed_statements.append(sql)
        if "read_chat_generation_context_snapshot" in sql:
            self.observed_snapshot_identities.append((params["worker_token"], params["worker_epoch"]))
        result = await self.connection.execute(text(sql), params)
        if "checkpoint_chat_generation" in sql:
            checkpoint = (await self.connection.execute(text(
                f'''SELECT checkpoint_seq, checkpoint_delta, partial_content,
                           safe_partial_content, worker_epoch
                      FROM "{self.schema}".chat_generation_private_checkpoints
                     WHERE generation_id=:generation_id'''
            ), {"generation_id": params["generation_id"]})).mappings().one()
            self.observed_checkpoints.append(dict(checkpoint))
        return result

    async def commit(self):
        await self.transaction.commit()


async def _install_worker_integration_schema(connection, schema: str, migration_dir: Path) -> None:
    """Install the same UUID-isolated lifecycle schema used by the migration harness."""
    await connection.exec_driver_sql(f'GRANT USAGE ON SCHEMA "{schema}" TO authenticated, service_role')
    await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".conversations (
        id uuid PRIMARY KEY, user_id uuid NOT NULL, workspace_id uuid
    )''')
    await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".workspaces (
        id uuid PRIMARY KEY, user_id uuid NOT NULL
    )''')
    await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".documents (
        id uuid PRIMARY KEY, workspace_id uuid NOT NULL, user_id uuid NOT NULL,
        original_filename text NOT NULL
    )''')
    await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".document_chunks (
        id uuid PRIMARY KEY, document_id uuid NOT NULL, workspace_id uuid NOT NULL,
        user_id uuid NOT NULL, content text NOT NULL,
        page_number_start integer NOT NULL, page_number_end integer NOT NULL,
        token_count integer NOT NULL DEFAULT 0
    )''')
    await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".messages (
        id uuid PRIMARY KEY, conversation_id uuid NOT NULL
            REFERENCES "{schema}".conversations(id) ON DELETE CASCADE,
        role varchar(32) NOT NULL CHECK (role IN ('user','assistant','system')),
        content text NOT NULL, citations jsonb DEFAULT '[]'::jsonb,
        generation_status varchar(16), generation_metadata jsonb,
        created_at timestamptz NOT NULL DEFAULT timezone('utc'::text, now()),
        CHECK ((role = 'assistant' AND generation_status IN
            ('completed','incomplete','interrupted','blocked','failed','unverified'))
            OR (role <> 'assistant' AND generation_status IS NULL))
    )''')
    await connection.exec_driver_sql(f'ALTER TABLE "{schema}".conversations ENABLE ROW LEVEL SECURITY')
    await connection.exec_driver_sql(f'ALTER TABLE "{schema}".messages ENABLE ROW LEVEL SECURITY')
    await connection.exec_driver_sql(f'''CREATE POLICY "Users can insert messages in their conversations"
        ON "{schema}".messages FOR INSERT TO authenticated WITH CHECK (
            EXISTS (SELECT 1 FROM "{schema}".conversations c
                WHERE c.id = conversation_id AND c.user_id = auth.uid()))''')
    await connection.exec_driver_sql(f'''CREATE POLICY c_select ON "{schema}".conversations
        FOR SELECT TO authenticated USING (user_id = auth.uid())''')
    await connection.exec_driver_sql(f'''CREATE POLICY c_delete ON "{schema}".conversations
        FOR DELETE TO authenticated USING (user_id = auth.uid())''')
    await connection.exec_driver_sql(f'''CREATE POLICY m_select ON "{schema}".messages
        FOR SELECT TO authenticated USING (EXISTS (SELECT 1 FROM "{schema}".conversations c
            WHERE c.id = conversation_id AND c.user_id = auth.uid()))''')
    await connection.exec_driver_sql(f'''CREATE POLICY m_delete ON "{schema}".messages
        FOR DELETE TO authenticated USING (EXISTS (SELECT 1 FROM "{schema}".conversations c
            WHERE c.id = conversation_id AND c.user_id = auth.uid()))''')
    await connection.exec_driver_sql(f'REVOKE ALL ON "{schema}".messages FROM PUBLIC, anon, authenticated, service_role')
    await connection.exec_driver_sql(f'GRANT SELECT, DELETE ON "{schema}".conversations TO authenticated')
    await connection.exec_driver_sql(f'GRANT SELECT ON "{schema}".messages TO authenticated')
    await connection.exec_driver_sql(f'GRANT INSERT, DELETE ON "{schema}".messages TO authenticated')
    import sqlparse
    for migration in MIGRATIONS:
        migration_sql = (migration_dir / migration).read_text(encoding="utf-8").replace(
            "public.", f'"{schema}".'
        )
        for statement in sqlparse.split(migration_sql):
            if statement.strip():
                await connection.exec_driver_sql(statement)


@pytest.mark.asyncio
async def test_chat_generation_worker_postgres_rpc_integration():
    """Exercise ChatGenerationWorker end-to-end against disposable PostgreSQL RPCs."""
    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run chat generation worker PostgreSQL integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    from app.llm.base import GenerationOutcome, GenerationTerminal, TextDelta
    from app.services.chat_generation_worker import ChatGenerationWorker

    schema = f"codex_chat_worker_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    schema_created = False
    owner = uuid.uuid4()
    conversation_a_id, conversation_b_id = uuid.uuid4(), uuid.uuid4()
    generation_a_id, generation_b_id = uuid.uuid4(), uuid.uuid4()
    observed_checkpoints: list[dict] = []
    observed_statements: list[str] = []
    observed_snapshot_identities: list[tuple] = []
    provider_events: list[tuple] = []

    class FakeGeminiProvider:
        async def generate_events(self, *, prompt, system_instruction, max_output_tokens):
            provider_events.append(("called", prompt, system_instruction, max_output_tokens))
            assert prompt == "Captured prompt"
            assert system_instruction == "Captured system instruction"
            assert max_output_tokens == 8192
            provider_events.append(("delta", "Integration answer"))
            yield TextDelta("Integration answer")
            await asyncio.sleep(0.04)
            provider_events.append(("delta", " with streamed chunks."))
            yield TextDelta(" with streamed chunks.")
            provider_events.append(("terminal", GenerationOutcome.COMPLETED, "STOP"))
            yield GenerationTerminal(GenerationOutcome.COMPLETED, finish_reason="STOP")

    provider_configs = []

    def fake_provider_factory(config):
        provider_configs.append(config)
        return FakeGeminiProvider()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def session_factory():
        session = _IsolatedWorkerSession(
            engine, schema, observed_checkpoints, observed_statements,
            observed_snapshot_identities,
        )
        async with session:
            yield session

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)
            await connection.execute(text(f'''INSERT INTO "{schema}".conversations(id,user_id)
                VALUES (:conversation_a,:owner),(:conversation_b,:owner)'''),
                {"conversation_a": conversation_a_id, "conversation_b": conversation_b_id, "owner": owner})

        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(
                connection, schema, generation_id=generation_a_id,
                conversation_id=conversation_a_id, user_id=owner,
                content="exercise stale worker fencing",
            )
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            dispatch_token_a = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:generation_id,20)'
            ), {"generation_id": generation_a_id})
            assert dispatch_token_a is not None
            claim_a = (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:generation_id,:dispatch_token,20)'
            ), {"generation_id": generation_a_id, "dispatch_token": dispatch_token_a})).mappings().one()
            assert claim_a["state"] == "running"
            stale_token = uuid.uuid4()
            stale_epoch = int(claim_a["worker_epoch"]) + 1
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,:epoch,1,'stale','stale','')'''),
                {"id": generation_a_id, "token": claim_a["worker_token"], "epoch": stale_epoch}) is False
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".heartbeat_chat_generation_worker_status(:id,:token,:epoch,20)'''),
                {"id": generation_a_id, "token": stale_token, "epoch": claim_a["worker_epoch"]})).first() is None
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".read_chat_generation_context_snapshot(:id,:token,:epoch)'''),
                {"id": generation_a_id, "token": stale_token, "epoch": claim_a["worker_epoch"]})).first() is None
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','generation_complete','stale','[]'::jsonb,NULL)'''),
                {"id": generation_a_id, "token": stale_token, "epoch": claim_a["worker_epoch"]}) is None

        # Generation B is queued independently; the worker itself must consume
        # its dispatch token and perform the only worker claim for this record.
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(
                connection, schema, generation_id=generation_b_id,
                conversation_id=conversation_b_id, user_id=owner,
                content="exercise snapshot-only worker execution",
            )
        from app.services.chat_generation_context import verify_snapshot_for_execution
        async with engine.connect() as connection:
            accepted_snapshot = (await connection.execute(text(f'''SELECT snapshot_version,
                    snapshot_payload, context_hash
                FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''),
                {"id": generation_b_id})).mappings().one()
        snapshot_b = verify_snapshot_for_execution(
            accepted_snapshot["snapshot_payload"],
            str(accepted_snapshot["context_hash"]),
            int(accepted_snapshot["snapshot_version"]),
        )
        assert len(snapshot_b.prompt_plan) == 1
        assert snapshot_b.prompt_plan[0].prompt == "Captured prompt"
        assert snapshot_b.prompt_plan[0].generation_config.provider == "gemini"
        assert snapshot_b.prompt_plan[0].generation_config.model == "gemini-test-model"
        assert snapshot_b.prompt_plan[0].generation_config.thinking_level == "medium"
        assert snapshot_b.prompt_plan[0].max_output_tokens == 8192
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            dispatch_token_b = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:generation_id,20)'
            ), {"generation_id": generation_b_id})
            assert dispatch_token_b is not None

        worker = ChatGenerationWorker(
            session_factory=session_factory,
            provider_factory=fake_provider_factory,
            heartbeat_seconds=0.01,
            token_counter=lambda value: 1,
        )
        message_id = await worker.run(generation_b_id, dispatch_token_b)
        async with engine.begin() as connection:
            run = (await connection.execute(text(f'''SELECT state, termination_reason, worker_token,
                    worker_epoch, worker_heartbeat_at, assistant_message_id
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": generation_b_id})).mappings().one()
            messages = (await connection.execute(text(f'''SELECT id, content, generation_status,
                    generation_metadata
                FROM "{schema}".messages WHERE generation_id=:id AND role='assistant' '''),
                {"id": generation_b_id})).all()
            assert await connection.scalar(text(f'''SELECT count(*) FROM
                "{schema}".chat_generation_private_checkpoints WHERE generation_id=:id'''),
                {"id": generation_b_id}) == 0

            run_a = (await connection.execute(text(f'''SELECT state FROM
                "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": generation_a_id})).one()
            assert run_a.state == "running"

        persisted_content = messages[0].content if messages else None
        persisted_metadata = messages[0].generation_metadata if messages else None
        assert run["state"] == "completed", (
            f"worker finalized state={run['state']!r} reason={run['termination_reason']!r}; "
            f"assistant_content={persisted_content!r} metadata={persisted_metadata!r}"
        )
        assert run["termination_reason"] == "generation_complete"
        assert run["worker_token"] is not None
        assert run["worker_epoch"] >= 1
        assert run["worker_heartbeat_at"] is not None
        assert message_id is not None
        assert run["assistant_message_id"] is not None
        assert str(run["assistant_message_id"]) == message_id
        assert len(messages) == 1
        assert str(messages[0].id) == message_id
        assert messages[0].content == "Integration answer with streamed chunks."
        assert messages[0].generation_status == "completed"
        assert len(provider_configs) == 1
        assert provider_configs[0] == snapshot_b.prompt_plan[0].generation_config
        assert provider_configs[0].provider == "gemini"
        assert provider_configs[0].model == "gemini-test-model"
        assert provider_configs[0].thinking_level == "medium"
        assert provider_configs[0].generation_parameters.max_output_tokens == 8192
        assert provider_events == [
            ("called", "Captured prompt", "Captured system instruction", 8192),
            ("delta", "Integration answer"),
            ("delta", " with streamed chunks."),
            ("terminal", GenerationOutcome.COMPLETED, "STOP"),
        ]
        assert len(observed_snapshot_identities) == 1
        assert observed_snapshot_identities[0] == (run["worker_token"], run["worker_epoch"])
        assert len(observed_checkpoints) == 2
        assert [item["checkpoint_seq"] for item in observed_checkpoints] == [1, 2]
        assert all(item["safe_partial_content"] == "" for item in observed_checkpoints)
        assert any("read_chat_generation_context_snapshot" in statement for statement in observed_statements)
        assert any("heartbeat_chat_generation_worker_status" in statement for statement in observed_statements)
        assert sum("claim_chat_generation_worker" in statement for statement in observed_statements) == 1
        assert sum("finalize_chat_generation_worker" in statement for statement in observed_statements) == 1

    finally:
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()


@pytest.mark.asyncio
async def test_chat_generation_migration_lifecycle_rls_fencing_and_cleanup():
    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run chat generation migration integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_chat_generation_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    owner = uuid.uuid4()
    other_owner = uuid.uuid4()
    conversation_id = uuid.uuid4()
    other_conversation_id = uuid.uuid4()
    writer = None
    writer_tx = None
    acceptance_task = None
    competing_tasks: set[asyncio.Task] = set()

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            await connection.exec_driver_sql(f'GRANT USAGE ON SCHEMA "{schema}" TO authenticated, service_role')
            await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".conversations (
                id uuid PRIMARY KEY, user_id uuid NOT NULL, workspace_id uuid
            )''')
            await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".workspaces (
                id uuid PRIMARY KEY, user_id uuid NOT NULL
            )''')
            await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".documents (
                id uuid PRIMARY KEY, workspace_id uuid NOT NULL, user_id uuid NOT NULL,
                original_filename text NOT NULL
            )''')
            await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".document_chunks (
                id uuid PRIMARY KEY, document_id uuid NOT NULL, workspace_id uuid NOT NULL,
                user_id uuid NOT NULL, content text NOT NULL,
                page_number_start integer NOT NULL, page_number_end integer NOT NULL,
                token_count integer NOT NULL DEFAULT 0
            )''')
            await connection.exec_driver_sql(f'''CREATE TABLE "{schema}".messages (
                id uuid PRIMARY KEY, conversation_id uuid NOT NULL
                    REFERENCES "{schema}".conversations(id) ON DELETE CASCADE,
                role varchar(32) NOT NULL CHECK (role IN ('user','assistant','system')),
                content text NOT NULL, citations jsonb DEFAULT '[]'::jsonb,
                generation_status varchar(16), generation_metadata jsonb,
                created_at timestamptz NOT NULL DEFAULT timezone('utc'::text, now()),
                CHECK ((role = 'assistant' AND generation_status IN
                    ('completed','incomplete','interrupted','blocked','failed','unverified'))
                    OR (role <> 'assistant' AND generation_status IS NULL))
            )''')
            await connection.exec_driver_sql(f'ALTER TABLE "{schema}".conversations ENABLE ROW LEVEL SECURITY')
            await connection.exec_driver_sql(f'ALTER TABLE "{schema}".messages ENABLE ROW LEVEL SECURITY')
            await connection.exec_driver_sql(f'''CREATE POLICY "Users can insert messages in their conversations"
                ON "{schema}".messages FOR INSERT TO authenticated WITH CHECK (
                    EXISTS (SELECT 1 FROM "{schema}".conversations c
                        WHERE c.id = conversation_id AND c.user_id = auth.uid()))''')
            await connection.exec_driver_sql(f'''CREATE POLICY c_select ON "{schema}".conversations
                FOR SELECT TO authenticated USING (user_id = auth.uid())''')
            await connection.exec_driver_sql(f'''CREATE POLICY c_delete ON "{schema}".conversations
                FOR DELETE TO authenticated USING (user_id = auth.uid())''')
            await connection.exec_driver_sql(f'''CREATE POLICY m_select ON "{schema}".messages
                FOR SELECT TO authenticated USING (EXISTS (SELECT 1 FROM "{schema}".conversations c
                    WHERE c.id = conversation_id AND c.user_id = auth.uid()))''')
            await connection.exec_driver_sql(f'''CREATE POLICY m_delete ON "{schema}".messages
                FOR DELETE TO authenticated USING (EXISTS (SELECT 1 FROM "{schema}".conversations c
                    WHERE c.id = conversation_id AND c.user_id = auth.uid()))''')
            await connection.exec_driver_sql(f'REVOKE ALL ON "{schema}".messages FROM PUBLIC, anon, authenticated, service_role')
            await connection.exec_driver_sql(f'GRANT SELECT, DELETE ON "{schema}".conversations TO authenticated')
            await connection.exec_driver_sql(f'GRANT SELECT ON "{schema}".messages TO authenticated')
            await connection.exec_driver_sql(f'GRANT INSERT, DELETE ON "{schema}".messages TO authenticated')
            conversation_read_boundary = (await connection.execute(text('''
                SELECT has_table_privilege('authenticated', :conv_table, 'SELECT'),
                       has_table_privilege('service_role', :conv_table, 'SELECT'),
                       has_table_privilege('authenticated', :msg_table, 'SELECT'),
                       has_table_privilege('service_role', :msg_table, 'SELECT'),
                       has_table_privilege('service_role', :msg_table, 'INSERT')
            '''), {
                "conv_table": f'"{schema}".conversations',
                "msg_table": f'"{schema}".messages',
            })).one()
            assert conversation_read_boundary == (True, False, True, False, False)
            await connection.execute(text(f'''INSERT INTO "{schema}".conversations(id,user_id)
                VALUES (:c1,:u1),(:c2,:u2)'''), {"c1": conversation_id, "u1": owner,
                                                 "c2": other_conversation_id, "u2": other_owner})
            import sqlparse
            for migration in MIGRATIONS:
                sql = (migration_dir / migration).read_text(encoding="utf-8").replace(
                    "public.", f'"{schema}".'
                )
                for statement in sqlparse.split(sql):
                    if statement.strip():
                        await connection.exec_driver_sql(statement)

        # Run.state is the sole status source; no shadow terminal_status field.
        async with engine.begin() as connection:
            acceptance_signatures = (await connection.execute(text('''
                SELECT p.pronargs, ARRAY(
                    SELECT format_type(arg_type, NULL)
                      FROM unnest(p.proargtypes::oid[]) WITH ORDINALITY AS args(arg_type, arg_position)
                     ORDER BY arg_position
                )
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='create_chat_generation_with_snapshot'
            '''), {"schema": schema})).all()
            assert acceptance_signatures == [(
                15,
                ["uuid", "uuid", "uuid", "bigint", "text", "text", "text",
                 "uuid", "uuid", "uuid", "smallint", "jsonb", "text", "text", "text"],
            )]
            acceptance_access = (await connection.execute(text('''
                SELECT has_function_privilege('service_role', p.oid, 'EXECUTE'),
                       has_function_privilege('authenticated', p.oid, 'EXECUTE'),
                       has_function_privilege('anon', p.oid, 'EXECUTE'),
                       NOT EXISTS (
                           SELECT 1 FROM aclexplode(COALESCE(p.proacl, acldefault('f', p.proowner))) acl
                            WHERE acl.grantee = 0 AND acl.privilege_type = 'EXECUTE'
                       ),
                       p.prosecdef, p.proconfig
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='create_chat_generation_with_snapshot'
            '''), {"schema": schema})).one()
            assert acceptance_access[0:5] == (True, False, False, True, True)
            assert any("search_path=pg_catalog, public, auth, pg_temp" in item
                       for item in acceptance_access[5])
            internal_acceptance_access = (await connection.execute(text('''
                SELECT has_function_privilege('service_role', p.oid, 'EXECUTE'),
                       has_function_privilege('authenticated', p.oid, 'EXECUTE'),
                       has_function_privilege('anon', p.oid, 'EXECUTE'),
                       NOT EXISTS (
                           SELECT 1 FROM aclexplode(COALESCE(p.proacl, acldefault('f', p.proowner))) acl
                            WHERE acl.grantee = 0 AND acl.privilege_type = 'EXECUTE'
                       )
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema
                   AND p.proname='create_chat_generation_with_snapshot_service_internal'
            '''), {"schema": schema})).one()
            assert internal_acceptance_access == (False, False, False, True)
            generation_validator_access = (await connection.execute(text('''
                SELECT has_function_privilege('service_role', p.oid, 'EXECUTE'),
                       has_function_privilege('authenticated', p.oid, 'EXECUTE'),
                       has_function_privilege('anon', p.oid, 'EXECUTE'),
                       NOT EXISTS (
                           SELECT 1 FROM aclexplode(COALESCE(p.proacl, acldefault('f', p.proowner))) acl
                            WHERE acl.grantee = 0 AND acl.privilege_type = 'EXECUTE'
                       )
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema
                   AND p.proname='_validate_generation_configuration_snapshot_v2'
            '''), {"schema": schema})).one()
            assert generation_validator_access == (False, False, False, True)
            acceptance_owner_boundary = (await connection.execute(text('''
                SELECT wrapper.proowner = internal.proowner,
                       has_function_privilege(wrapper.proowner, internal.oid, 'EXECUTE')
                  FROM pg_proc AS wrapper
                  JOIN pg_namespace AS wrapper_schema ON wrapper_schema.oid=wrapper.pronamespace
                  JOIN pg_proc AS internal
                    ON internal.proname='create_chat_generation_with_snapshot_service_internal'
                  JOIN pg_namespace AS internal_schema ON internal_schema.oid=internal.pronamespace
                 WHERE wrapper_schema.nspname=:schema
                   AND wrapper.proname='create_chat_generation_with_snapshot'
                   AND internal_schema.nspname=:schema
            '''), {"schema": schema})).one()
            assert acceptance_owner_boundary == (True, True)

            terminal_status_column = await connection.scalar(text('''SELECT count(*) FROM information_schema.columns
                WHERE table_schema=:schema AND table_name='chat_generation_runs' AND column_name='terminal_status' '''),
                {"schema": schema})
            assert terminal_status_column == 0
            snapshot_access = (await connection.execute(text('''
                SELECT c.relrowsecurity,
                       has_table_privilege('authenticated', c.oid, 'SELECT'),
                       has_table_privilege('anon', c.oid, 'SELECT'),
                       has_table_privilege('service_role', c.oid, 'SELECT')
                  FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                 WHERE n.nspname=:schema AND c.relname='chat_generation_context_snapshots'
            '''), {"schema": schema})).one()
            assert snapshot_access == (True, False, False, False)
            snapshot_reader_acl = (await connection.execute(text('''
                SELECT has_function_privilege('service_role', p.oid, 'EXECUTE'),
                       has_function_privilege('authenticated', p.oid, 'EXECUTE'),
                       has_function_privilege('anon', p.oid, 'EXECUTE'),
                       p.prosecdef, p.proconfig
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='read_chat_generation_context_snapshot'
            '''), {"schema": schema})).one()
            assert snapshot_reader_acl[0:4] == (True, False, False, True)
            assert any("search_path=pg_catalog, public, pg_temp" in item
                       for item in snapshot_reader_acl[4])
            status_heartbeat_acl = (await connection.execute(text('''
                SELECT has_function_privilege('service_role', p.oid, 'EXECUTE'),
                       has_function_privilege('authenticated', p.oid, 'EXECUTE'),
                       has_function_privilege('anon', p.oid, 'EXECUTE'), p.prosecdef, p.proconfig,
                       NOT EXISTS (
                           SELECT 1 FROM aclexplode(COALESCE(p.proacl, acldefault('f', p.proowner))) acl
                            WHERE acl.grantee = 0 AND acl.privilege_type = 'EXECUTE'
                       )
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='heartbeat_chat_generation_worker_status'
            '''), {"schema": schema})).one()
            assert status_heartbeat_acl[0:4] == (True, False, False, True)
            assert any("search_path=pg_catalog, public, pg_temp" in item
                       for item in status_heartbeat_acl[4])
            assert status_heartbeat_acl[5] is True
            status_heartbeat_result = (await connection.execute(text('''
                SELECT pg_get_function_result(p.oid)
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='heartbeat_chat_generation_worker_status'
            '''), {"schema": schema})).scalar_one()
            assert status_heartbeat_result == "TABLE(state text, cancellation_reason text)"
            worker_claim_paths = (await connection.execute(text('''
                SELECT p.proconfig
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='claim_chat_generation_worker'
                 ORDER BY p.pronargs
            '''), {"schema": schema})).scalars().all()
            assert len(worker_claim_paths) == 2
            assert all(any("search_path=pg_catalog, public, pg_temp" in setting
                           for setting in path) for path in worker_claim_paths)

            # Deferred integrity trigger function must be SECURITY DEFINER with
            # minimal search_path and revoked direct EXECUTE for all non-owner roles.
            integrity_fn_acl = (await connection.execute(text('''
                SELECT has_function_privilege('service_role', p.oid, 'EXECUTE'),
                       has_function_privilege('authenticated', p.oid, 'EXECUTE'),
                       has_function_privilege('anon', p.oid, 'EXECUTE'),
                       NOT EXISTS (
                           SELECT 1 FROM aclexplode(COALESCE(p.proacl, acldefault('f', p.proowner))) acl
                            WHERE acl.grantee = 0 AND acl.privilege_type = 'EXECUTE'
                       ),
                       p.prosecdef, p.proconfig
                  FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                 WHERE n.nspname=:schema AND p.proname='assert_chat_generation_integrity'
            '''), {"schema": schema})).one()
            assert integrity_fn_acl[0:5] == (False, False, False, True, True)
            assert any("search_path=pg_catalog, pg_temp" in item
                       for item in integrity_fn_acl[5])

        # Direct execution of assert_chat_generation_integrity() is denied for all roles.
        for caller_role in ("anon", "authenticated", "service_role"):
            async with engine.begin() as connection:
                await _as_role(connection, caller_role, owner if caller_role != "anon" else None)
                with pytest.raises(DBAPIError) as direct_trigger_call:
                    async with connection.begin_nested():
                        await connection.exec_driver_sql(
                            f'DO $$ BEGIN PERFORM "{schema}".assert_chat_generation_integrity(); END $$;'
                        )
                assert direct_trigger_call.value.orig.sqlstate in {"42501", "0A000"}

        # Production ACL proof: service_role direct SELECT on messages still fails 42501.
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            with pytest.raises(DBAPIError) as sr_msg_denied:
                async with connection.begin_nested():
                    await connection.execute(text(f'SELECT count(*) FROM "{schema}".messages'))
            assert sr_msg_denied.value.orig.sqlstate == "42501"

        # The authenticated role must be unable to invoke the atomic acceptance
        # RPC, even with a valid owner and a fully valid snapshot payload.
        denied_generation = uuid.uuid4()
        denied_snapshot = _generation_snapshot("authenticated acceptance denied")
        denied_canonical = json.dumps(denied_snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        denied_request_obj = {
            "content": "authenticated acceptance denied", "mode": "Detailed Guidance",
            "workspace_id": None, "document_id": None, "active_document_id": None,
        }
        denied_request = json.dumps(denied_request_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            denied_version = await connection.scalar(text(
                f'SELECT conversation_version FROM "{schema}".conversations WHERE id=:id'
            ), {"id": conversation_id})
            with pytest.raises(DBAPIError) as authenticated_acceptance:
                async with connection.begin_nested():
                    await connection.execute(text(f'''SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                        :gid,:cid,:uid,:version,:fingerprint,:content,'Detailed Guidance',NULL,NULL,NULL,2::smallint,
                        CAST(:snapshot AS jsonb),:digest,:canonical_snapshot,:canonical_request)'''), {
                        "gid": denied_generation, "cid": conversation_id, "uid": owner,
                        "version": denied_version,
                        "fingerprint": hashlib.sha256(denied_request.encode("utf-8")).hexdigest(),
                        "content": "authenticated acceptance denied", "snapshot": denied_canonical,
                        "digest": hashlib.sha256(denied_canonical.encode("utf-8")).hexdigest(),
                        "canonical_snapshot": denied_canonical, "canonical_request": denied_request,
                    })
            assert authenticated_acceptance.value.orig.sqlstate == "42501"
        async with engine.begin() as connection:
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": denied_generation}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".messages
                WHERE conversation_id=:cid AND content=:content'''), {
                    "cid": conversation_id, "content": "authenticated acceptance denied"
                }) == 0

        # Every message write path advances the monotonic conversation version.
        version_conversation = uuid.uuid4()
        version_message = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, version_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            assert await connection.scalar(text(
                f'SELECT conversation_version FROM "{schema}".conversations WHERE id=:id'
            ), {"id": version_conversation}) == 0
            await connection.execute(text(f'''INSERT INTO "{schema}".messages(
                id,conversation_id,role,content) VALUES (:mid,:cid,'user','version one')'''),
                {"mid": version_message, "cid": version_conversation})
        async with engine.begin() as connection:
            inspection_context = (await connection.execute(text('''
                SELECT current_user = session_user,
                       has_table_privilege(current_user, :table_name, 'SELECT')
            '''), {"table_name": f'"{schema}".conversations'})).one()
            assert inspection_context == (True, True)
            assert await connection.scalar(text(
                f'SELECT conversation_version FROM "{schema}".conversations WHERE id=:id'
            ), {"id": version_conversation}) == 1
        async with engine.begin() as connection:
            await connection.execute(text(f'''UPDATE "{schema}".messages
                SET content='version two' WHERE id=:id'''), {"id": version_message})
        async with engine.begin() as connection:
            assert await connection.scalar(text(
                f'SELECT conversation_version FROM "{schema}".conversations WHERE id=:id'
            ), {"id": version_conversation}) == 2
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await connection.execute(text(f'DELETE FROM "{schema}".messages WHERE id=:id'),
                                     {"id": version_message})
        async with engine.begin() as connection:
            assert await connection.scalar(text(
                f'SELECT conversation_version FROM "{schema}".conversations WHERE id=:id'
            ), {"id": version_conversation}) == 3

        # Moving a message bumps the old and new conversation versions.
        move_source, move_target, move_message = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, move_source, owner)
            await _insert_conversation(connection, schema, move_target, owner)
            await connection.execute(text(f'''INSERT INTO "{schema}".messages(
                id,conversation_id,role,content) VALUES (:mid,:cid,'user','move me')'''),
                {"mid": move_message, "cid": move_source})
        async with engine.begin() as connection:
            await connection.execute(text(f'''UPDATE "{schema}".messages
                SET conversation_id=:target WHERE id=:mid'''),
                {"target": move_target, "mid": move_message})
        async with engine.begin() as connection:
            versions = (await connection.execute(text(f'''SELECT id,conversation_version
                FROM "{schema}".conversations WHERE id IN (:source,:target) ORDER BY id'''),
                {"source": move_source, "target": move_target})).all()
            version_by_id = {row.id: row.conversation_version for row in versions}
            assert version_by_id == {move_source: 2, move_target: 1}

        # A message transaction that owns the conversation row first makes the
        # competing acceptance block, then fail stale after that writer commits.
        version_race_conversation, race_message = uuid.uuid4(), uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, version_race_conversation, owner)
        writer = await engine.connect()
        writer_tx = await writer.begin()
        await _as_role(writer, "authenticated", owner)
        await writer.execute(text(f'''INSERT INTO "{schema}".messages(
            id,conversation_id,role,content) VALUES (:mid,:cid,'user','racing write')'''),
            {"mid": race_message, "cid": version_race_conversation})
        accepted_started = asyncio.Event()
        application_name = f"snapshot_accept_race_{uuid.uuid4().hex}"

        async def accept_during_write():
            async with engine.connect() as connection:
                transaction = await connection.begin()
                try:
                    await _as_role(connection, "authenticated", owner)
                    await connection.execute(text("SELECT set_config('application_name', :name, true)"),
                                             {"name": application_name})
                    accepted_started.set()
                    result = await _create_generation(connection, schema,
                        generation_id=uuid.uuid4(), conversation_id=version_race_conversation,
                        user_id=owner, content="racing generation")
                    await transaction.commit()
                    return result
                except BaseException:
                    await transaction.rollback()
                    raise

        acceptance_task = asyncio.create_task(accept_during_write())
        await accepted_started.wait()
        await _wait_for_lock_waiter(engine, application_name, task=acceptance_task)
        await writer_tx.commit()
        await writer.close()
        with pytest.raises(DBAPIError) as stale_race:
            await acceptance_task
        assert stale_race.value.orig.sqlstate == "40001"
        async with engine.begin() as connection:
            assert await connection.scalar(text(f'''SELECT conversation_version
                FROM "{schema}".conversations WHERE id=:id'''),
                {"id": version_race_conversation}) == 1
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_runs
                WHERE conversation_id=:id'''), {"id": version_race_conversation}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".messages
                WHERE conversation_id=:id'''), {"id": version_race_conversation}) == 1

        # Authenticated acceptance cannot substitute another workspace or
        # document, nor attach evidence whose chunk is not the stored source.
        secured_workspace, other_workspace = uuid.uuid4(), uuid.uuid4()
        owned_document, foreign_document = uuid.uuid4(), uuid.uuid4()
        evidence_chunk = uuid.uuid4()
        workspace_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await connection.execute(text(f'''INSERT INTO "{schema}".workspaces(id,user_id)
                VALUES (:w1,:owner),(:w2,:other)'''), {
                "w1": secured_workspace, "w2": other_workspace, "owner": owner, "other": other_owner,
            })
            await connection.execute(text(f'''INSERT INTO "{schema}".documents(
                id,workspace_id,user_id,original_filename) VALUES
                (:owned,:workspace,:owner,'owned.pdf'),(:foreign,:workspace,:other,'foreign.pdf')'''), {
                "owned": owned_document, "foreign": foreign_document,
                "workspace": secured_workspace, "owner": owner, "other": other_owner,
            })
            await connection.execute(text(f'''INSERT INTO "{schema}".document_chunks(
                id,document_id,workspace_id,user_id,content,page_number_start,page_number_end,token_count)
                VALUES (:id,:doc,:workspace,:owner,'Stored evidence',4,4,2)'''), {
                "id": evidence_chunk, "doc": owned_document,
                "workspace": secured_workspace, "owner": owner,
            })
            await _insert_conversation(connection, schema, workspace_conversation, owner, secured_workspace)

        def acceptance_payload(doc_id, *, chunk_id=None, evidence=False, workspace_id=secured_workspace,
                               content="secure snapshot request", system_instruction=None,
                               snapshot_overrides=None):
            snapshot = _generation_snapshot(content)
            snapshot["workspace_id"] = str(workspace_id) if workspace_id else None
            snapshot["selected_document_ids"] = [str(doc_id)] if doc_id else []
            if system_instruction is not None:
                snapshot["system_instruction"] = system_instruction
            if evidence:
                snapshot["evidence"] = [{
                    "source_index": 1, "document_id": str(doc_id), "document_name": "owned.pdf",
                    "chunk_id": str(chunk_id), "page_start": 4, "page_end": 4,
                    "content": "Stored evidence",
                }]
                snapshot["citation_sources"] = [{
                    "source_index": 1, "document_id": str(doc_id), "document_name": "owned.pdf",
                    "chunk_id": str(chunk_id), "page_start": 4, "page_end": 4,
                }]
            if snapshot_overrides:
                snapshot.update(snapshot_overrides)
            canonical_snapshot = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            identity = {
                "content": content, "mode": "Detailed Guidance",
                "workspace_id": str(workspace_id) if workspace_id else None,
                "document_id": str(doc_id) if doc_id else None, "active_document_id": None,
            }
            canonical_request = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            return content, canonical_snapshot, canonical_request

        async def attempt_protected_accept(connection, *, conversation, workspace, doc_id, chunk_id=None,
                                           evidence=False, corrupt_hash=False, corrupt_fingerprint=False,
                                           content="secure snapshot request", system_instruction=None,
                                           snapshot_overrides=None, generation_id=None, request_user_id=None):
            content, canonical_snapshot, canonical_request = acceptance_payload(
                doc_id, chunk_id=chunk_id, evidence=evidence, workspace_id=workspace,
                content=content, system_instruction=system_instruction,
                snapshot_overrides=snapshot_overrides,
            )
            version = await connection.scalar(text(f'''SELECT conversation_version FROM
                "{schema}".conversations WHERE id=:id'''), {"id": conversation})
            fingerprint = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
            digest = hashlib.sha256(canonical_snapshot.encode("utf-8")).hexdigest()
            if corrupt_hash:
                digest = "0" * 64 if digest != "0" * 64 else "1" * 64
            if corrupt_fingerprint:
                fingerprint = "0" * 64 if fingerprint != "0" * 64 else "1" * 64
            await _as_role(connection, "service_role", owner)
            return await connection.execute(text(f'''SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                :gid,:cid,:uid,:version,:fingerprint,:content,'Detailed Guidance',:workspace,:doc,NULL,2::smallint,
                CAST(:snapshot AS jsonb),:digest,:canonical_snapshot,:canonical_request)'''), {
                "gid": generation_id or uuid.uuid4(), "cid": conversation,
                "uid": request_user_id or owner, "version": version,
                "fingerprint": fingerprint, "content": content, "workspace": workspace, "doc": doc_id,
                "snapshot": canonical_snapshot, "digest": digest,
                "canonical_snapshot": canonical_snapshot, "canonical_request": canonical_request,
            })

        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as wrong_user:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=secured_workspace, doc_id=owned_document, request_user_id=other_owner)
            assert wrong_user.value.orig.sqlstate == "42501"
            with pytest.raises(DBAPIError) as wrong_workspace:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=other_workspace, doc_id=owned_document)
            assert wrong_workspace.value.orig.sqlstate == "42501"
            with pytest.raises(DBAPIError) as foreign_doc:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=secured_workspace, doc_id=foreign_document)
            assert foreign_doc.value.orig.sqlstate == "42501"
            with pytest.raises(DBAPIError) as foreign_chunk:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=secured_workspace, doc_id=owned_document,
                        chunk_id=uuid.uuid4(), evidence=True)
            assert foreign_chunk.value.orig.sqlstate == "42501"
            with pytest.raises(DBAPIError) as forged_citation_metadata:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=secured_workspace, doc_id=owned_document,
                        chunk_id=evidence_chunk, evidence=True,
                        snapshot_overrides={"citation_sources": [{
                            "source_index": 1, "document_id": str(owned_document),
                            "document_name": "owned.pdf", "chunk_id": str(evidence_chunk),
                            "page_start": 999, "page_end": 4,
                        }]})
            assert forged_citation_metadata.value.orig.sqlstate == "22023"
            with pytest.raises(DBAPIError) as wrong_context_hash:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=secured_workspace, doc_id=owned_document, corrupt_hash=True)
            assert wrong_context_hash.value.orig.sqlstate == "22023"
            with pytest.raises(DBAPIError) as wrong_request_hash:
                async with connection.begin_nested():
                    await attempt_protected_accept(connection, conversation=workspace_conversation,
                        workspace=secured_workspace, doc_id=owned_document, corrupt_fingerprint=True)
            assert wrong_request_hash.value.orig.sqlstate == "22023"

        # A stale context version rejects acceptance before any generation rows
        # or user message are written.
        stale_generation = uuid.uuid4()
        stale_content = "stale context request"
        stale_snapshot = _generation_snapshot(stale_content)
        stale_canonical = json.dumps(stale_snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        stale_request = {
            "content": stale_content, "mode": "Detailed Guidance", "workspace_id": None,
            "document_id": None, "active_document_id": None,
        }
        stale_canonical_request = json.dumps(stale_request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        stale_fingerprint = hashlib.sha256(stale_canonical_request.encode("utf-8")).hexdigest()
        stale_hash = hashlib.sha256(stale_canonical.encode("utf-8")).hexdigest()
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as stale_context:
                async with connection.begin_nested():
                    await _as_role(connection, "service_role", owner)
                    await connection.execute(text(f'''SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                        :gid,:cid,:uid,0,:fingerprint,:content,'Detailed Guidance',NULL,NULL,NULL,2::smallint,
                        CAST(:snapshot AS jsonb),:hash,:canonical_snapshot,:canonical_request)'''), {
                        "gid": stale_generation, "cid": version_conversation, "uid": owner,
                        "fingerprint": stale_fingerprint, "content": stale_content,
                        "snapshot": stale_canonical, "hash": stale_hash,
                        "canonical_snapshot": stale_canonical,
                        "canonical_request": stale_canonical_request,
                    })
            assert stale_context.value.orig.sqlstate == "40001"
        async with engine.begin() as connection:
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": stale_generation}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".messages
                WHERE conversation_id=:cid AND content=:content'''),
                {"cid": version_conversation, "content": stale_content}) == 0

        # The canonical byte count is calculated by the table trigger before
        # CHECK constraints run. Oversized acceptance must roll back every
        # earlier write made by the atomic RPC.
        oversized_conversation = uuid.uuid4()
        oversized_generation = uuid.uuid4()
        oversized_content = "oversized canonical request"
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, oversized_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as oversized_snapshot:
                async with connection.begin_nested():
                    await attempt_protected_accept(
                        connection, conversation=oversized_conversation, workspace=None, doc_id=None,
                        content=oversized_content, system_instruction="x" * 3_500_000,
                        snapshot_overrides={"routing_decisions": {
                            "canonical_byte_count": 1, "jsonb_rendered_byte_count": 1,
                        }},
                        generation_id=oversized_generation,
                    )
            assert oversized_snapshot.value.orig.sqlstate == "23514"
        async with engine.begin() as connection:
            rolled_back = (await connection.execute(text(f'''SELECT
                (SELECT count(*) FROM "{schema}".chat_generation_runs WHERE generation_id=:id),
                (SELECT count(*) FROM "{schema}".messages WHERE conversation_id=:cid),
                (SELECT count(*) FROM "{schema}".chat_generation_private_checkpoints WHERE generation_id=:id),
                (SELECT count(*) FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id),
                (SELECT conversation_version FROM "{schema}".conversations WHERE id=:cid)'''), {
                "id": oversized_generation, "cid": oversized_conversation,
            })).one()
            assert rolled_back == (0, 0, 0, 0, 0)

        # This payload is compact enough for the canonical cap but expands
        # beyond 4 MiB when PostgreSQL renders JSONB with separator spaces.
        # Forged count-like fields in the payload cannot bypass the RPC's
        # database-side JSONB size check.
        jsonb_conversation = uuid.uuid4()
        jsonb_generation = uuid.uuid4()
        jsonb_content = "oversized JSONB request"
        jsonb_size_probe = [""] * 1_100_000
        jsonb_snapshot_overrides = {
            "routing_decisions": {
                "jsonb_size_probe": jsonb_size_probe,
                "canonical_byte_count": 1,
                "jsonb_rendered_byte_count": 1,
            },
        }
        _, jsonb_canonical_snapshot, _ = acceptance_payload(
            None, workspace_id=None, content=jsonb_content,
            snapshot_overrides=jsonb_snapshot_overrides,
        )
        assert len(jsonb_canonical_snapshot.encode("utf-8")) <= 3_500_000
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, jsonb_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            rendered_jsonb_bytes = await connection.scalar(text(
                "SELECT octet_length(CAST(:payload AS jsonb)::text)"
            ), {"payload": jsonb_canonical_snapshot})
            assert rendered_jsonb_bytes > 4_194_304
            with pytest.raises(DBAPIError) as oversized_jsonb:
                async with connection.begin_nested():
                    await attempt_protected_accept(
                        connection, conversation=jsonb_conversation, workspace=None, doc_id=None,
                        content=jsonb_content, snapshot_overrides=jsonb_snapshot_overrides,
                        generation_id=jsonb_generation,
                    )
            assert oversized_jsonb.value.orig.sqlstate == "22001"
        async with engine.begin() as connection:
            rolled_back = (await connection.execute(text(f'''SELECT
                (SELECT count(*) FROM "{schema}".chat_generation_runs WHERE generation_id=:id),
                (SELECT count(*) FROM "{schema}".messages WHERE conversation_id=:cid),
                (SELECT count(*) FROM "{schema}".chat_generation_private_checkpoints WHERE generation_id=:id),
                (SELECT count(*) FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id),
                (SELECT conversation_version FROM "{schema}".conversations WHERE id=:cid)'''), {
                "id": jsonb_generation, "cid": jsonb_conversation,
            })).one()
            assert rolled_back == (0, 0, 0, 0, 0)

        # Force a failure at the final snapshot insert and prove the RPC rolls
        # back its earlier user message, run, and checkpoint writes.
        rollback_conversation = uuid.uuid4()
        rollback_generation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, rollback_conversation, owner)
            await connection.exec_driver_sql(f'''CREATE FUNCTION "{schema}".reject_snapshot_insert()
                RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
                    RAISE EXCEPTION 'forced snapshot insert failure' USING ERRCODE='P0001';
                END $$''')
            await connection.exec_driver_sql(f'''CREATE TRIGGER reject_snapshot_insert_trg
                BEFORE INSERT ON "{schema}".chat_generation_context_snapshots
                FOR EACH ROW EXECUTE FUNCTION "{schema}".reject_snapshot_insert()''')
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as forced_failure:
                async with connection.begin_nested():
                    await _create_generation(connection, schema, generation_id=rollback_generation,
                                             conversation_id=rollback_conversation, user_id=owner)
            assert forced_failure.value.orig.sqlstate == "P0001"
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'''DROP TRIGGER reject_snapshot_insert_trg
                ON "{schema}".chat_generation_context_snapshots''')
            await connection.exec_driver_sql(f'DROP FUNCTION "{schema}".reject_snapshot_insert()')
            rolled_back = (await connection.execute(text(f'''SELECT
                (SELECT count(*) FROM "{schema}".chat_generation_runs WHERE generation_id=:id),
                (SELECT count(*) FROM "{schema}".messages WHERE conversation_id=:cid),
                (SELECT count(*) FROM "{schema}".chat_generation_private_checkpoints WHERE generation_id=:id),
                (SELECT count(*) FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id),
                (SELECT conversation_version FROM "{schema}".conversations WHERE id=:cid)'''), {
                "id": rollback_generation, "cid": rollback_conversation,
            })).one()
            assert rolled_back == (0, 0, 0, 0, 0)

        # Legacy C1 creation remains present as a deliberate fail-closed API.
        legacy_generation = uuid.uuid4()
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as legacy_rejected:
                async with connection.begin_nested():
                    await connection.execute(text(f'''SELECT * FROM "{schema}".create_chat_generation(
                        :gid,:cid,:uid,:fingerprint,'legacy request','Detailed Guidance',NULL,NULL,NULL)'''), {
                        "gid": legacy_generation, "cid": version_conversation, "uid": owner,
                        "fingerprint": uuid.uuid4().hex * 2,
                    })
            assert legacy_rejected.value.orig.sqlstate == "0A000"
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": legacy_generation}) == 0

        # A run inserted through any legacy/direct path without a snapshot is
        # never eligible for dispatch.
        no_snapshot_conversation = uuid.uuid4()
        no_snapshot_generation = uuid.uuid4()
        no_snapshot_message = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, no_snapshot_conversation, owner)
            await connection.execute(text(f'''INSERT INTO "{schema}".messages(
                id,conversation_id,role,content) VALUES (:mid,:cid,'user','no snapshot')'''), {
                "mid": no_snapshot_message, "cid": no_snapshot_conversation,
            })
            await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_runs(
                generation_id,conversation_id,user_id,user_message_id,request_fingerprint,chat_mode)
                VALUES (:gid,:cid,:uid,:mid,:fingerprint,'Detailed Guidance')'''), {
                "gid": no_snapshot_generation, "cid": no_snapshot_conversation, "uid": owner,
                "mid": no_snapshot_message, "fingerprint": uuid.uuid4().hex * 2,
            })
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": no_snapshot_generation}) is None
        manual_dispatch_token = uuid.uuid4()
        async with engine.begin() as connection:
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET state='dispatching', dispatch_token=:token,
                    dispatch_lease_expires_at=clock_timestamp()+interval '60 seconds'
                WHERE generation_id=:id'''), {"token": manual_dispatch_token, "id": no_snapshot_generation})
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'''), {
                "id": no_snapshot_generation, "dispatch": manual_dispatch_token,
            })).first() is None
            no_snapshot_state = (await connection.execute(text(f'''SELECT state,worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": no_snapshot_generation})).one()
            assert no_snapshot_state == ("dispatching", None, 0)
        # This manually fabricated dispatch exists only to exercise the
        # worker-claim snapshot guard. Restore it so a long lifecycle test
        # cannot leave an unrelated expired dispatch for the global requeue RPC.
        async with engine.begin() as connection:
            reset_no_snapshot_dispatch = await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET state='queued', dispatch_token=NULL, dispatch_lease_expires_at=NULL
                WHERE generation_id=:id AND state='dispatching' AND dispatch_token=:token'''), {
                "id": no_snapshot_generation, "token": manual_dispatch_token,
            })
            assert reset_no_snapshot_dispatch.rowcount == 1

        # Supplied values never control either size constraint: the BEFORE
        # trigger overwrites them with byte lengths derived from the payload.
        caller_count_snapshot = _generation_snapshot("caller supplied counts")
        caller_count_canonical = json.dumps(
            caller_count_snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
        forged_oversized_snapshot = _generation_snapshot("forged oversized counts")
        forged_oversized_snapshot["routing_decisions"] = jsonb_snapshot_overrides["routing_decisions"]
        forged_oversized_canonical = json.dumps(
            forged_oversized_snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
        assert len(forged_oversized_canonical.encode("utf-8")) <= 3_500_000
        async with engine.begin() as connection:
            rendered_jsonb_bytes = await connection.scalar(text(
                "SELECT octet_length(CAST(:payload AS jsonb)::text)"
            ), {"payload": forged_oversized_canonical})
            assert rendered_jsonb_bytes > 4_194_304
            with pytest.raises(DBAPIError) as forged_counts:
                async with connection.begin_nested():
                    await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_context_snapshots(
                        generation_id,snapshot_version,snapshot_payload,canonical_snapshot,context_hash,
                        canonical_byte_count,jsonb_rendered_byte_count)
                        VALUES (:id,1,CAST(:snapshot AS jsonb),:canonical,:hash,1,1)'''), {
                        "id": no_snapshot_generation,
                        "snapshot": forged_oversized_canonical,
                        "canonical": forged_oversized_canonical,
                        "hash": hashlib.sha256(forged_oversized_canonical.encode("utf-8")).hexdigest(),
                    })
            assert forged_counts.value.orig.sqlstate == "23514"
            assert await connection.scalar(text(f'''SELECT count(*)
                FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''), {
                "id": no_snapshot_generation,
            }) == 0
            await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_context_snapshots(
                generation_id,snapshot_version,snapshot_payload,canonical_snapshot,context_hash,
                canonical_byte_count,jsonb_rendered_byte_count)
                VALUES (:id,1,CAST(:snapshot AS jsonb),:canonical,:hash,1,1)'''), {
                "id": no_snapshot_generation,
                "snapshot": caller_count_canonical,
                "canonical": caller_count_canonical,
                "hash": hashlib.sha256(caller_count_canonical.encode("utf-8")).hexdigest(),
            })
            generated_counts = (await connection.execute(text(f'''SELECT
                canonical_byte_count,
                octet_length(convert_to(canonical_snapshot,'UTF8')),
                jsonb_rendered_byte_count,
                octet_length(snapshot_payload::text)
                FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''), {
                "id": no_snapshot_generation,
            })).one()
            assert generated_counts[0:2] == (
                len(caller_count_canonical.encode("utf-8")),
                len(caller_count_canonical.encode("utf-8")),
            )
            assert generated_counts[2] == generated_counts[3]
            assert generated_counts[0] != 1 and generated_counts[2] != 1

        # Owner access to the run does not imply snapshot table access. The
        # service-only reader requires a live worker identity and verifies an
        # unavailable/mismatched identity returns no data.
        read_generation = uuid.uuid4()
        read_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, read_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=read_generation,
                                     conversation_id=read_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'''SELECT snapshot_payload
                        FROM "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''),
                        {"id": read_generation})
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'''SELECT * FROM
                        "{schema}".read_chat_generation_context_snapshot(:id,NULL,NULL)'''),
                        {"id": read_generation})
        async with engine.begin() as connection:
            with pytest.raises(DBAPIError) as immutable:
                async with connection.begin_nested():
                    await connection.execute(text(f'''UPDATE "{schema}".chat_generation_context_snapshots
                        SET context_hash=:hash WHERE generation_id=:id'''), {
                        "id": read_generation, "hash": "0" * 64,
                    })
            assert immutable.value.orig.sqlstate == "55000"
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            dispatch = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": read_generation})
            claim = (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": read_generation, "dispatch": dispatch})).one()
            snapshot_row = (await connection.execute(text(f'''SELECT * FROM
                "{schema}".read_chat_generation_context_snapshot(:id,:token,:epoch)'''), {
                "id": read_generation, "token": claim.worker_token, "epoch": claim.worker_epoch,
            })).one()
            assert snapshot_row.snapshot_payload["original_request"] == "question"
            assert snapshot_row.context_hash
            assert snapshot_row.canonical_byte_count == len(snapshot_row.canonical_snapshot.encode("utf-8"))
            rendered_snapshot_bytes = await connection.scalar(text(
                "SELECT octet_length(CAST(:canonical AS jsonb)::text)"
            ), {"canonical": snapshot_row.canonical_snapshot})
            assert snapshot_row.jsonb_rendered_byte_count == rendered_snapshot_bytes
            assert hashlib.sha256(snapshot_row.canonical_snapshot.encode("utf-8")).hexdigest() == snapshot_row.context_hash
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".read_chat_generation_context_snapshot(:id,:token,:epoch)'''), {
                "id": read_generation, "token": uuid.uuid4(), "epoch": claim.worker_epoch,
            })).first() is None
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".read_chat_generation_context_snapshot(:id,:token,:epoch)'''), {
                "id": read_generation, "token": claim.worker_token, "epoch": claim.worker_epoch + 1,
            })).first() is None
            read_message = await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','test','done','[]'::jsonb,NULL)'''), {
                "id": read_generation, "token": claim.worker_token, "epoch": claim.worker_epoch,
            })
            assert read_message is not None

        async with engine.begin() as connection:
            assert await connection.scalar(text(f'''SELECT count(*) FROM
                "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''),
                {"id": read_generation}) == 0

        # Deleting a conversation cascades through the run to its private
        # snapshot, including when the generation never reaches finalization.
        cascade_conversation = uuid.uuid4()
        cascade_generation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, cascade_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=cascade_generation,
                                     conversation_id=cascade_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await connection.execute(text(f'DELETE FROM "{schema}".conversations WHERE id=:id'),
                                     {"id": cascade_conversation})
        async with engine.begin() as connection:
            assert await connection.scalar(text(f'''SELECT count(*) FROM
                "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''),
                {"id": cascade_generation}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM
                "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": cascade_generation}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM
                "{schema}".messages WHERE conversation_id=:id'''),
                {"id": cascade_conversation}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM
                "{schema}".conversations WHERE id=:id'''),
                {"id": cascade_conversation}) == 0

        # Same-ID retries return the existing durable run and user message;
        # different payload fingerprints are rejected without a duplicate row.
        generation_id = uuid.uuid4()
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            first = await _create_generation(connection, schema, generation_id=generation_id,
                conversation_id=conversation_id, user_id=owner)
            again = await _create_generation(connection, schema, generation_id=generation_id,
                conversation_id=conversation_id, user_id=owner)
            assert first.generation_id == again.generation_id == generation_id
            assert first.state == again.state == "queued"
            assert first.user_message_id == again.user_message_id
            assert first.reused is False and again.reused is True
            with pytest.raises(DBAPIError) as reused_id:
                async with connection.begin_nested():
                    await _create_generation(connection, schema, generation_id=generation_id,
                        conversation_id=conversation_id, user_id=owner, content="different request")
            assert reused_id.value.orig.sqlstate == "23505"
            assert reused_id.value.orig.__cause__.message == (
                "generation_id was already used for a different request"
            )
            with pytest.raises(DBAPIError) as active_conflict:
                async with connection.begin_nested():
                    await _create_generation(connection, schema, generation_id=uuid.uuid4(),
                        conversation_id=conversation_id, user_id=owner, content="second request")
            _assert_active_generation_conflict(active_conflict.value)
            existing_counts = (await connection.execute(text(f'''SELECT
                (SELECT count(*) FROM "{schema}".messages WHERE conversation_id=:cid AND role='user'),
                (SELECT count(*) FROM "{schema}".chat_generation_runs WHERE conversation_id=:cid)'''),
                {"cid": conversation_id})).one()
            assert existing_counts == (1, 1)

        # Concurrent same-ID starts serialize on the idempotency key.
        same_id = uuid.uuid4()
        same_id_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, same_id_conversation, owner)

        async def same_id_start():
            async with engine.begin() as connection:
                await _as_role(connection, "authenticated", owner)
                return await _create_generation(connection, schema, generation_id=same_id,
                    conversation_id=same_id_conversation, user_id=owner)

        same_results = await asyncio.gather(same_id_start(), same_id_start())
        assert len({row.user_message_id for row in same_results}) == 1
        assert sorted(row.reused for row in same_results) == [False, True]

        # Distinct IDs racing for the same conversation serialize on the
        # conversation row and return a stable domain conflict before inserting
        # a second user message. The partial index remains the final DB guard.
        race_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, race_conversation, owner)

        async def competing_start():
            async with engine.begin() as connection:
                await _as_role(connection, "authenticated", owner)
                await asyncio.wait_for(race_ready.wait(), timeout=10)
                return await _create_generation(connection, schema, generation_id=uuid.uuid4(),
                    conversation_id=race_conversation, user_id=owner)

        race_ready = asyncio.Barrier(2)
        competing_results = await asyncio.gather(
            competing_start(), competing_start(), return_exceptions=True
        )
        conflicts = [result for result in competing_results if isinstance(result, DBAPIError)]
        assert len(conflicts) == 1
        _assert_active_generation_conflict(conflicts[0])
        winner = next(result for result in competing_results if result is not conflicts[0])
        assert winner.state == "queued" and winner.reused is False
        async with engine.begin() as connection:
            counts = (await connection.execute(text(f'''SELECT
                (SELECT count(*) FROM "{schema}".messages WHERE conversation_id=:cid AND role='user'),
                (SELECT count(*) FROM "{schema}".chat_generation_runs WHERE conversation_id=:cid)'''),
                {"cid": race_conversation})).one()
            assert counts == (1, 1)

        # Different conversations lock independently and can be created in
        # parallel by the same owner.
        parallel_conversations = [uuid.uuid4(), uuid.uuid4()]
        async with engine.begin() as connection:
            await connection.execute(text(f'''INSERT INTO "{schema}".conversations(id,user_id)
                VALUES (:c1,:uid),(:c2,:uid)'''),
                {"c1": parallel_conversations[0], "c2": parallel_conversations[1], "uid": owner})

        both_created = asyncio.Barrier(2)

        async def start_in_conversation(conversation):
            async with engine.begin() as connection:
                await _as_role(connection, "authenticated", owner)
                created = await _create_generation(connection, schema, generation_id=uuid.uuid4(),
                    conversation_id=conversation, user_id=owner)
                # Both inserts must finish while both transactions are open.
                await asyncio.wait_for(both_created.wait(), timeout=10)
                return created

        parallel_results = await asyncio.gather(*(start_in_conversation(cid) for cid in parallel_conversations))
        assert len({row.generation_id for row in parallel_results}) == 2

        # Bypass the RPC to prove the partial unique index still rejects an
        # invalid active duplicate as the final database-level invariant.
        async with engine.begin() as connection:
            with pytest.raises(IntegrityError) as duplicate_error:
                async with connection.begin_nested():
                    duplicate_user_message = uuid.uuid4()
                    duplicate_generation = uuid.uuid4()
                    await connection.execute(text(f'''INSERT INTO "{schema}".messages(
                        id,conversation_id,role,content) VALUES (:mid,:cid,'user','index guard probe')'''),
                        {"mid": duplicate_user_message, "cid": race_conversation})
                    await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_runs(
                        generation_id,conversation_id,user_id,user_message_id,request_fingerprint,chat_mode)
                        VALUES (:gid,:cid,:uid,:mid,:fingerprint,'detailed')'''),
                        {"gid": duplicate_generation, "cid": race_conversation, "uid": owner,
                         "mid": duplicate_user_message, "fingerprint": uuid.uuid4().hex * 2})
            assert duplicate_error.value.orig.sqlstate == "23505"
            assert duplicate_error.value.orig.__cause__.constraint_name == (
                "chat_generation_one_active_per_conversation_idx"
            )

        # Dispatch and worker claim, private checkpoints, terminal finalization.
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id)'
            ), {"id": generation_id})).first() is None
            legacy_state = (await connection.execute(text(f'''SELECT state,worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": generation_id})).one()
            assert legacy_state == ("queued", None, 0)
            dispatch_token = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id, 30)'
            ), {"id": generation_id})
            assert dispatch_token is not None
            claim = (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id, :dispatch, 20)'
            ), {"id": generation_id, "dispatch": dispatch_token})).one()
            assert claim.state == "running"
            identity_before_null_calls = (await connection.execute(text(f'''SELECT state,worker_token,
                worker_epoch,worker_heartbeat_at,worker_lease_expires_at,assistant_message_id
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": generation_id})).one()
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,NULL::uuid,:epoch,1,'null token','null token','null token')'''),
                {"id": generation_id, "epoch": claim.worker_epoch}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,NULL::bigint,1,'null epoch','null epoch','null epoch')'''),
                {"id": generation_id, "token": claim.worker_token}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".heartbeat_chat_generation(
                :id,NULL::uuid,:epoch,20)'''),
                {"id": generation_id, "epoch": claim.worker_epoch}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".heartbeat_chat_generation(
                :id,:token,NULL::bigint,20)'''),
                {"id": generation_id, "token": claim.worker_token}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,NULL::uuid,:epoch,'completed','null token','null token','[]'::jsonb,NULL)'''),
                {"id": generation_id, "epoch": claim.worker_epoch}) is None
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,NULL::bigint,'completed','null epoch','null epoch','[]'::jsonb,NULL)'''),
                {"id": generation_id, "token": claim.worker_token}) is None
            identity_after_null_calls = (await connection.execute(text(f'''SELECT state,worker_token,
                worker_epoch,worker_heartbeat_at,worker_lease_expires_at,assistant_message_id
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": generation_id})).one()
            assert identity_after_null_calls == identity_before_null_calls
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_private_checkpoints
                WHERE generation_id=:id AND checkpoint_seq<>0'''), {"id": generation_id}) == 0
            assert (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": generation_id, "dispatch": dispatch_token})).first() is None
            assert (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,20)'
            ), {"id": generation_id})).first() is None
            checkpointed = await connection.scalar(text(
                f'''SELECT "{schema}".checkpoint_chat_generation(
                    :id,:token,:epoch,1,'safe delta','private raw','approved partial')'''
            ), {"id": generation_id, "token": claim.worker_token, "epoch": claim.worker_epoch})
            assert checkpointed is True
            checkpoint = (await connection.execute(text(f'''SELECT checkpoint_delta,checkpoint_seq,
                partial_content,safe_partial_content,worker_epoch,updated_at
                FROM "{schema}".chat_generation_private_checkpoints WHERE generation_id=:id'''),
                {"id": generation_id})).one()
            assert checkpoint.checkpoint_delta == "safe delta"
            assert checkpoint.checkpoint_seq == 1
            assert checkpoint.partial_content == "private raw"
            assert checkpoint.safe_partial_content == "approved partial"
            assert checkpoint.worker_epoch == claim.worker_epoch and checkpoint.updated_at is not None
            message_id = await connection.scalar(text(
                f'''SELECT "{schema}".finalize_chat_generation_worker(
                    :id,:token,:epoch,'completed','normal_finish','canonical answer',
                    '[]'::jsonb,jsonb_build_object('ok', true))'''
            ), {"id": generation_id, "token": claim.worker_token, "epoch": claim.worker_epoch})
            assert message_id is not None
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','normal_finish','retry body','[]'::jsonb,NULL)'''),
                {"id": generation_id, "token": claim.worker_token,
                 "epoch": claim.worker_epoch}) == message_id
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','normal_finish','wrong token','[]'::jsonb,NULL)'''),
                {"id": generation_id, "token": uuid.uuid4(),
                 "epoch": claim.worker_epoch}) is None
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','normal_finish','old epoch','[]'::jsonb,NULL)'''),
                {"id": generation_id, "token": claim.worker_token,
                 "epoch": claim.worker_epoch - 1}) is None
            retained_identity = (await connection.execute(text(f'''SELECT worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": generation_id})).one()
            assert retained_identity == (claim.worker_token, claim.worker_epoch)
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_private_checkpoints
                WHERE generation_id=:id'''), {"id": generation_id}) == 0
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_subscribers
                WHERE generation_id=:id'''), {"id": generation_id}) == 0
            stale_checkpoint = await connection.scalar(text(
                f'''SELECT "{schema}".checkpoint_chat_generation(
                    :id,:token,:epoch,2,'late','late overwrite','late safe')'''
            ), {"id": generation_id, "token": claim.worker_token, "epoch": claim.worker_epoch})
            stale_final = await connection.scalar(text(
                f'''SELECT "{schema}".finalize_chat_generation_worker(
                    :id,:token,:epoch,'failed','late_failure','late overwrite','[]'::jsonb,NULL)'''
            ), {"id": generation_id, "token": claim.worker_token, "epoch": claim.worker_epoch})
            assert stale_checkpoint is False and stale_final == message_id

        async with engine.begin() as connection:
            state, linked_id, count = (await connection.execute(text(f'''
                SELECT r.state, r.assistant_message_id,
                       (SELECT count(*) FROM "{schema}".messages m WHERE m.generation_id=r.generation_id)
                  FROM "{schema}".chat_generation_runs r WHERE r.generation_id=:id
            '''), {"id": generation_id})).one()
            assert (state, linked_id, count) == ("completed", message_id, 1)
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'''INSERT INTO "{schema}".messages(
                        id,conversation_id,role,content,generation_status,generation_id)
                        VALUES (:id,:conversation,'assistant','mismatch','completed',:generation)'''),
                        {"id": uuid.uuid4(), "conversation": other_conversation_id, "generation": generation_id})
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'''INSERT INTO "{schema}".messages(
                        id,conversation_id,role,content,generation_status,generation_id)
                        VALUES (:id,:conversation,'assistant','duplicate','completed',:generation)'''),
                        {"id": uuid.uuid4(), "conversation": conversation_id, "generation": generation_id})
            # Deferred integrity trigger must still reject invalid generation/message status mismatch with 23514.
            with pytest.raises(DBAPIError) as mismatch_status_err:
                async with connection.begin_nested():
                    await connection.execute(text(f'''UPDATE "{schema}".messages
                        SET generation_status='failed' WHERE id=:mid'''), {"mid": message_id})
                    await connection.exec_driver_sql("SET CONSTRAINTS ALL IMMEDIATE")
            assert mismatch_status_err.value.orig.sqlstate == "23514"

        # Owner RLS hides another user's run; private checkpoint permissions do
        # not expose even rejected raw content, and history contains no checkpoint.
        blocked_id = uuid.uuid4()
        blocked_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, blocked_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            blocked = await _create_generation(connection, schema, generation_id=blocked_id,
                conversation_id=blocked_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_private_checkpoints
                SET partial_content='blocked secret', checkpoint_delta='blocked secret',
                    safe_partial_content='approved safe view', checkpoint_seq=7 WHERE generation_id=:id'''),
                {"id": blocked_id})
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", other_owner)
            visible = await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": blocked_id})
            assert visible == 0
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            reader_acl = (await connection.execute(text(f'''SELECT p.prosecdef,p.proconfig,
                has_function_privilege('authenticated',CAST(:signature AS text),'EXECUTE'),
                has_function_privilege('anon',CAST(:signature AS text),'EXECUTE'),
                has_function_privilege('service_role',CAST(:signature AS text),'EXECUTE'),
                has_table_privilege('authenticated',CAST(:checkpoint_table AS text),'SELECT')
                FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                WHERE n.nspname=:schema AND p.proname='read_chat_generation_safe_checkpoint' '''),
                {"signature": f'"{schema}".read_chat_generation_safe_checkpoint(uuid)',
                 "checkpoint_table": f'"{schema}".chat_generation_private_checkpoints',
                 "schema": schema})).one()
            assert reader_acl[0] is True
            assert "search_path=pg_catalog, pg_temp" in reader_acl[1]
            assert reader_acl[2:] == (True, False, False, False)
            safe_result = await connection.execute(text(
                f'SELECT * FROM "{schema}".read_chat_generation_safe_checkpoint(:id)'
            ), {"id": blocked_id})
            safe_row = safe_result.one()
            assert safe_row == (7, "approved safe view")
            assert set(safe_result.keys()) == {"checkpoint_seq", "safe_partial_content"}
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'SELECT * FROM "{schema}".chat_generation_private_checkpoints'))
            history = (await connection.execute(text(f'''SELECT content FROM "{schema}".messages
                WHERE conversation_id=:conversation_id AND content='blocked secret' '''),
                {"conversation_id": blocked_conversation})).all()
            assert history == []
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", other_owner)
            safe_result = await connection.execute(text(
                f'SELECT * FROM "{schema}".read_chat_generation_safe_checkpoint(:id)'
            ), {"id": blocked_id})
            assert safe_result.all() == []
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'''SELECT * FROM
                        "{schema}".chat_generation_context_snapshots WHERE generation_id=:id'''),
                        {"id": blocked_id})

        # Queued cancellation uses dispatcher finalization authority, not a
        # nonexistent worker token, and prevents dispatch.
        queued_id = uuid.uuid4()
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", other_owner)
            queued = await _create_generation(connection, schema, generation_id=queued_id,
                conversation_id=other_conversation_id, user_id=other_owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", other_owner)
            result = (await connection.execute(text(
                f'SELECT * FROM "{schema}".request_chat_generation_cancel(:id)'
            ), {"id": queued_id})).one()
            assert result.state == "interrupted" and result.assistant_message_id is not None
            queued_identity = (await connection.execute(text(f'''SELECT worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": queued_id})).one()
            assert queued_identity == (None, 0)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','late','late','[]'::jsonb,NULL)'''),
                {"id": queued_id, "token": uuid.uuid4(), "epoch": 1}) is None
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": queued_id}) is None

        # Dispatching cancellation terminalizes before a late worker claim.
        dispatch_cancel_id = uuid.uuid4()
        dispatch_cancel_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, dispatch_cancel_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=dispatch_cancel_id,
                conversation_id=dispatch_cancel_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": dispatch_cancel_id}) is not None
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            result = (await connection.execute(text(
                f'SELECT * FROM "{schema}".request_chat_generation_cancel(:id)'
            ), {"id": dispatch_cancel_id})).one()
            assert result.state == "interrupted" and result.assistant_message_id is not None
            dispatch_cancel_identity = (await connection.execute(text(f'''SELECT worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": dispatch_cancel_id})).one()
            assert dispatch_cancel_identity == (None, 0)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            late_claim = await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,20)'
            ), {"id": dispatch_cancel_id})
            assert late_claim.first() is None

        race_id = uuid.uuid4()
        race_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, race_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=race_id,
                conversation_id=race_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            race_dispatch_token = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": race_id})

        async def claim_during_cancel():
            async with engine.begin() as connection:
                await _as_role(connection, "service_role")
                claim = (await connection.execute(text(
                    f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
                ), {"id": race_id, "dispatch": race_dispatch_token})).first()
                if claim is not None:
                    assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                        :id,:token,:epoch,1,'unchecked citations','unchecked citations','safe partial')'''),
                        {"id": race_id, "token": claim.worker_token, "epoch": claim.worker_epoch}) is True
                return claim

        async def cancel_during_claim():
            async with engine.begin() as connection:
                await _as_role(connection, "authenticated", owner)
                return (await connection.execute(text(
                    f'SELECT * FROM "{schema}".request_chat_generation_cancel(:id)'
                ), {"id": race_id})).one()

        race_claim, _ = await asyncio.gather(claim_during_cancel(), cancel_during_claim())
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            race_state = await connection.scalar(text(
                f'SELECT state FROM "{schema}".chat_generation_runs WHERE generation_id=:id'
            ), {"id": race_id})
            if race_state == "cancel_requested":
                assert race_claim is not None
                await connection.execute(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                    :id,:token,:epoch,'completed','normal_finish','unchecked answer',
                    '[{{"url":"https://unvalidated.invalid"}}]'::jsonb,NULL)'''),
                    {"id": race_id, "token": race_claim.worker_token, "epoch": race_claim.worker_epoch})
            else:
                assert race_state == "interrupted" and race_claim is None
        async with engine.begin() as connection:
            race_row = (await connection.execute(text(f'''SELECT r.state,r.termination_reason,m.content,
                m.citations,m.generation_status,(SELECT count(*) FROM "{schema}".messages linked
                  WHERE linked.generation_id=r.generation_id)
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                  ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''), {"id": race_id})).one()
            assert race_row[0:2] == ("interrupted", "user_cancelled")
            assert race_row[2] == ("safe partial" if race_claim is not None else "Generation was cancelled before it started.")
            assert race_row[3:] == ([], "interrupted", 1)

        expired_dispatch_id = uuid.uuid4()
        expired_dispatch_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, expired_dispatch_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=expired_dispatch_id,
                conversation_id=expired_dispatch_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            old_dispatch = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": expired_dispatch_id})
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET dispatch_lease_expires_at=now()-interval '1 second' WHERE generation_id=:id'''),
                {"id": expired_dispatch_id})
            expired_dispatch_before_claim = (await connection.execute(text(f'''SELECT state,dispatch_token,
                dispatch_lease_expires_at,worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": expired_dispatch_id})).one()
            assert (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": expired_dispatch_id, "dispatch": old_dispatch})).first() is None
            expired_dispatch_after_claim = (await connection.execute(text(f'''SELECT state,dispatch_token,
                dispatch_lease_expires_at,worker_token,worker_epoch
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": expired_dispatch_id})).one()
            assert expired_dispatch_after_claim == expired_dispatch_before_claim
            expired_dispatch_rows = (await connection.execute(text(f'''SELECT generation_id
                FROM "{schema}".chat_generation_runs
                WHERE state='dispatching' AND dispatch_lease_expires_at <= now()
                ORDER BY generation_id'''))).scalars().all()
            assert expired_dispatch_rows == [expired_dispatch_id], expired_dispatch_rows
            assert await connection.scalar(text(f'SELECT "{schema}".requeue_expired_chat_generation_dispatches(10)')) == 1
            dispatch_row = (await connection.execute(text(f'''SELECT state,dispatch_token FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": expired_dispatch_id})).one()
            assert dispatch_row == ("queued", None)
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET next_dispatch_at=now() WHERE generation_id=:id'''),
                {"id": expired_dispatch_id})
            new_dispatch = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": expired_dispatch_id})
            assert new_dispatch is not None and new_dispatch != old_dispatch
            assert (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": expired_dispatch_id, "dispatch": old_dispatch})).first() is None
            new_claim = (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": expired_dispatch_id, "dispatch": new_dispatch})).one()
            assert new_claim.state == "running"
            assert (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": expired_dispatch_id, "dispatch": new_dispatch})).first() is None

        expired_exhaustion_id = uuid.uuid4()
        expired_exhaustion_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, expired_exhaustion_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=expired_exhaustion_id,
                conversation_id=expired_exhaustion_conversation, user_id=owner)
        for attempt in range(1, 6):
            async with engine.begin() as connection:
                await _as_role(connection, "service_role")
                await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                    SET next_dispatch_at=now() WHERE generation_id=:id'''), {"id": expired_exhaustion_id})
                dispatch = await connection.scalar(text(
                    f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
                ), {"id": expired_exhaustion_id})
                assert dispatch is not None
                await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                    SET dispatch_lease_expires_at=now()-interval '1 second',
                        last_dispatch_error='worker lease expired'
                    WHERE generation_id=:id'''), {"id": expired_exhaustion_id})
                assert await connection.scalar(text(
                    f'SELECT "{schema}".requeue_expired_chat_generation_dispatches(10)'
                )) == 1
                dispatch_state = await connection.scalar(text(
                    f'SELECT state FROM "{schema}".chat_generation_runs WHERE generation_id=:id'
                ), {"id": expired_exhaustion_id})
                assert dispatch_state == ("failed" if attempt == 5 else "queued")
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": expired_exhaustion_id}) is None
        async with engine.begin() as connection:
            exhaustion = (await connection.execute(text(f'''SELECT r.state,r.termination_reason,
                m.generation_status,r.worker_token,r.worker_epoch,
                (SELECT count(*) FROM "{schema}".messages linked
                  WHERE linked.generation_id=r.generation_id)
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                  ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''),
                {"id": expired_exhaustion_id})).one()
            assert exhaustion == ("failed", "worker_spawn_failed", "failed", None, 0, 1)

        exhausted_id = uuid.uuid4()
        exhausted_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, exhausted_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=exhausted_id,
                conversation_id=exhausted_conversation, user_id=owner)
        for attempt in range(1, 6):
            async with engine.begin() as connection:
                await _as_role(connection, "service_role")
                await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                    SET next_dispatch_at=now() WHERE generation_id=:id'''), {"id": exhausted_id})
                dispatch = await connection.scalar(text(
                    f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
                ), {"id": exhausted_id})
                assert dispatch is not None
                result = await connection.scalar(text(
                    f'''SELECT "{schema}".fail_chat_generation_dispatch(:id,:token,'modal spawn unavailable',5)'''
                ), {"id": exhausted_id, "token": dispatch})
                assert result == ("failed" if attempt == 5 else "queued")
        async with engine.begin() as connection:
            exhausted_row = (await connection.execute(text(f'''SELECT state,worker_token,worker_epoch,
                (SELECT count(*) FROM "{schema}".messages m WHERE m.generation_id=:id)
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": exhausted_id})).one()
            assert exhausted_row == ("failed", None, 0, 1)

        # Recovery fences a stale worker, finalizes only its last safe checkpoint,
        # and rejects all late worker writes.
        stale_id = uuid.uuid4()
        stale_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, stale_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=stale_id,
                conversation_id=stale_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            token = await connection.scalar(text(f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'), {"id": stale_id})
            claim = (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": stale_id, "dispatch": token})).one()
            await connection.execute(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,:epoch,1,'raw rejected','raw rejected','approved partial')'''),
                {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch})
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET worker_lease_expires_at=now()-interval '1 second' WHERE generation_id=:id'''), {"id": stale_id})
            null_epoch_recovery_before = (await connection.execute(text(f'''SELECT r.state,r.worker_token,
                r.worker_epoch,r.assistant_message_id,r.worker_lease_expires_at,r.termination_reason,
                cp.checkpoint_seq,cp.safe_partial_content
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".chat_generation_private_checkpoints cp
                  USING(generation_id) WHERE r.generation_id=:id'''), {"id": stale_id})).one()
            assert await connection.scalar(text(f'''SELECT "{schema}".recover_stale_chat_generation(
                :id,:token,NULL::bigint)'''),
                {"id": stale_id, "token": claim.worker_token}) is None
            assert await connection.scalar(text(f'''SELECT "{schema}".recover_stale_chat_generation(
                :id,NULL::uuid,:epoch)'''),
                {"id": stale_id, "epoch": claim.worker_epoch}) is None
            null_epoch_recovery_after = (await connection.execute(text(f'''SELECT r.state,r.worker_token,
                r.worker_epoch,r.assistant_message_id,r.worker_lease_expires_at,r.termination_reason,
                cp.checkpoint_seq,cp.safe_partial_content
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".chat_generation_private_checkpoints cp
                  USING(generation_id) WHERE r.generation_id=:id'''), {"id": stale_id})).one()
            assert null_epoch_recovery_after == null_epoch_recovery_before
            heartbeat_before = (await connection.execute(text(f'''SELECT worker_heartbeat_at,
                worker_lease_expires_at FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": stale_id})).one()
            assert await connection.scalar(text(f'''SELECT "{schema}".heartbeat_chat_generation(
                :id,:token,:epoch,20)'''),
                {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,:epoch,2,'late delta','late raw','late safe')'''),
                {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','late','late answer','[]'::jsonb,NULL)'''),
                {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch}) is None
        async with engine.begin() as connection:
            before_recovery = (await connection.execute(text(f'''SELECT cp.checkpoint_seq,
                cp.partial_content,cp.safe_partial_content,r.state,
                r.worker_heartbeat_at,r.worker_lease_expires_at,
                (SELECT count(*) FROM "{schema}".messages m WHERE m.generation_id=r.generation_id)
                FROM "{schema}".chat_generation_runs r
                JOIN "{schema}".chat_generation_private_checkpoints cp USING(generation_id)
                WHERE r.generation_id=:id'''), {"id": stale_id})).one()
            assert before_recovery == (1, "raw rejected", "approved partial", "running",
                                       heartbeat_before[0], heartbeat_before[1], 0)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            recovered = await connection.scalar(text(f'''SELECT "{schema}".recover_stale_chat_generation(
                :id,:token,:epoch)'''), {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch})
            assert recovered is not None
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,:epoch,2,'late','late','late')'''),
                {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch}) is False
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','late retry','late answer','[]'::jsonb,NULL)'''),
                {"id": stale_id, "token": claim.worker_token, "epoch": claim.worker_epoch}) is None
        async with engine.begin() as connection:
            final_row = (await connection.execute(text(f'''SELECT r.state,r.termination_reason,m.content,m.citations,
                r.worker_token,r.worker_epoch,m.id,(SELECT count(*) FROM "{schema}".messages linked
                    WHERE linked.generation_id=r.generation_id)
                FROM "{schema}".chat_generation_runs r
                JOIN "{schema}".messages m ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''),
                {"id": stale_id})).one()
            assert final_row == ("interrupted", "worker_lost", "approved partial", [], None,
                                 claim.worker_epoch + 1, recovered, 1)

        for cancel_reason, expected_reason in (
            ("user_requested", "user_cancelled"),
            ("all_subscribers_disconnected", "client_disconnected"),
        ):
            recovery_id = uuid.uuid4()
            recovery_conversation = uuid.uuid4()
            async with engine.begin() as connection:
                await _insert_conversation(connection, schema, recovery_conversation, owner)
            async with engine.begin() as connection:
                await _as_role(connection, "authenticated", owner)
                await _create_generation(connection, schema, generation_id=recovery_id,
                    conversation_id=recovery_conversation, user_id=owner)
            async with engine.begin() as connection:
                await _as_role(connection, "service_role")
                recovery_dispatch = await connection.scalar(text(
                    f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
                ), {"id": recovery_id})
                recovery_claim = (await connection.execute(text(
                    f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
                ), {"id": recovery_id, "dispatch": recovery_dispatch})).one()
                assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                    :id,:token,:epoch,1,'raw cancellation','raw cancellation','safe cancellation')'''),
                    {"id": recovery_id, "token": recovery_claim.worker_token,
                     "epoch": recovery_claim.worker_epoch}) is True
                await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs SET
                    state='cancel_requested',cancel_reason=:reason,
                    worker_lease_expires_at=clock_timestamp()-interval '1 second'
                    WHERE generation_id=:id'''), {"id": recovery_id, "reason": cancel_reason})
                recovery_message = await connection.scalar(text(f'''SELECT "{schema}".recover_stale_chat_generation(
                    :id,:token,:epoch)'''),
                    {"id": recovery_id, "token": recovery_claim.worker_token,
                     "epoch": recovery_claim.worker_epoch})
                assert recovery_message is not None
                assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                    :id,:token,:epoch,'completed','late','late','[]'::jsonb,NULL)'''),
                    {"id": recovery_id, "token": recovery_claim.worker_token,
                     "epoch": recovery_claim.worker_epoch}) is None
            async with engine.begin() as connection:
                recovery_result = (await connection.execute(text(f'''SELECT r.state,r.termination_reason,
                    m.content,m.citations,r.worker_token,r.worker_epoch,
                    (SELECT count(*) FROM "{schema}".messages linked WHERE linked.generation_id=r.generation_id)
                    FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                      ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''),
                    {"id": recovery_id})).one()
                assert recovery_result == ("interrupted", expected_reason, "safe cancellation", [],
                                           None, recovery_claim.worker_epoch + 1, 1)

        # Each worker write and recovery serialize on the generation row. The
        # competing call is verified in pg_stat_activity as lock-blocked before
        # the lock holder commits; this avoids relying on task scheduling.
        for operation in ("heartbeat", "checkpoint", "finalize"):
            generation_id, claim = await _create_claimed_generation(engine, schema, owner)
            async with engine.connect() as winner:
                winner_tx = await winner.begin()
                await _as_role(winner, "service_role")
                if operation == "heartbeat":
                    winner_result = await winner.scalar(text(f'''SELECT "{schema}".heartbeat_chat_generation(
                        :id,:token,:epoch,20)'''),
                        {"id": generation_id, "token": claim.worker_token,
                         "epoch": claim.worker_epoch})
                    assert winner_result is True
                elif operation == "checkpoint":
                    winner_result = await winner.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                        :id,:token,:epoch,1,'race delta','race raw','race safe')'''),
                        {"id": generation_id, "token": claim.worker_token,
                         "epoch": claim.worker_epoch})
                    assert winner_result is True
                else:
                    winner_result = await winner.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                        :id,:token,:epoch,'completed','normal_finish','winner answer','[]'::jsonb,NULL)'''),
                        {"id": generation_id, "token": claim.worker_token,
                         "epoch": claim.worker_epoch})
                    assert winner_result is not None
                blocked_recovery = await _start_competing_rpc(engine,
                    f"cg_{operation}_winner_{uuid.uuid4().hex[:8]}",
                    f'SELECT "{schema}".recover_stale_chat_generation(:id,:token,:epoch)',
                    {"id": generation_id, "token": claim.worker_token,
                     "epoch": claim.worker_epoch}, task_registry=competing_tasks)
                await winner_tx.commit()
                assert await blocked_recovery is None
            if operation != "finalize":
                async with engine.begin() as connection:
                    await _as_role(connection, "service_role")
                    assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                        :id,:token,:epoch,'completed','normal_finish','worker answer','[]'::jsonb,NULL)'''),
                        {"id": generation_id, "token": claim.worker_token,
                         "epoch": claim.worker_epoch}) is not None

        for operation in ("heartbeat", "checkpoint", "finalize"):
            generation_id, claim = await _create_claimed_generation(engine, schema, owner)
            async with engine.begin() as connection:
                await _as_role(connection, "service_role")
                if operation != "heartbeat":
                    assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                        :id,:token,:epoch,1,'safe delta','raw','safe before recovery')'''),
                        {"id": generation_id, "token": claim.worker_token,
                         "epoch": claim.worker_epoch}) is True
                await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                    SET worker_lease_expires_at=clock_timestamp()-interval '1 second'
                    WHERE generation_id=:id'''), {"id": generation_id})
            async with engine.connect() as winner:
                winner_tx = await winner.begin()
                await _as_role(winner, "service_role")
                recovered_id = await winner.scalar(text(f'''SELECT "{schema}".recover_stale_chat_generation(
                    :id,:token,:epoch)'''),
                    {"id": generation_id, "token": claim.worker_token,
                     "epoch": claim.worker_epoch})
                assert recovered_id is not None
                if operation == "heartbeat":
                    competing_sql = f'SELECT "{schema}".heartbeat_chat_generation(:id,:token,:epoch,20)'
                elif operation == "checkpoint":
                    competing_sql = f'''SELECT "{schema}".checkpoint_chat_generation(
                        :id,:token,:epoch,2,'late','late','late')'''
                else:
                    competing_sql = f'''SELECT "{schema}".finalize_chat_generation_worker(
                        :id,:token,:epoch,'completed','late','late','[]'::jsonb,NULL)'''
                blocked_worker = await _start_competing_rpc(engine,
                    f"cg_recovery_winner_{operation}_{uuid.uuid4().hex[:8]}",
                    competing_sql,
                    {"id": generation_id, "token": claim.worker_token,
                     "epoch": claim.worker_epoch}, task_registry=competing_tasks)
                await winner_tx.commit()
                rejected = await blocked_worker
                if operation == "finalize":
                    assert rejected is None
                else:
                    assert rejected is False
            async with engine.begin() as connection:
                final_content = (await connection.execute(text(f'''SELECT m.content,m.citations
                    FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                      ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''),
                    {"id": generation_id})).one()
                assert final_content[1] == []
                assert final_content[0] == (
                    "safe before recovery" if operation != "heartbeat"
                    else "Generation stopped unexpectedly. Please try again."
                )

        # Cancellation and worker finalization races use separate transactions
        # and are ordered by an observed row-lock wait in each direction.
        finalize_first_id, finalize_first_claim = await _create_claimed_generation(engine, schema, owner)
        async with engine.connect() as winner:
            winner_tx = await winner.begin()
            await _as_role(winner, "service_role")
            canonical_id = await winner.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','normal_finish','canonical winner','[]'::jsonb,NULL)'''),
                {"id": finalize_first_id, "token": finalize_first_claim.worker_token,
                 "epoch": finalize_first_claim.worker_epoch})
            assert canonical_id is not None
            blocked_cancel = await _start_competing_rpc(engine,
                f"cg_finalize_before_cancel_{uuid.uuid4().hex[:8]}",
                f'SELECT * FROM "{schema}".request_chat_generation_cancel(:id)',
                {"id": finalize_first_id}, role="authenticated", user_id=owner,
                task_registry=competing_tasks)
            await winner_tx.commit()
            cancellation_result = await blocked_cancel
            assert cancellation_result == ("completed", canonical_id)
        async with engine.begin() as connection:
            canonical = (await connection.execute(text(f'''SELECT r.state,m.content,m.generation_status,
                m.id,(SELECT count(*) FROM "{schema}".messages linked
                      WHERE linked.generation_id=r.generation_id)
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                  ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''),
                {"id": finalize_first_id})).one()
            assert canonical == ("completed", "canonical winner", "completed", canonical_id, 1)

        cancel_first_id, cancel_first_claim = await _create_claimed_generation(engine, schema, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,:epoch,1,'unsafe raw','unsafe raw','safe cancellation checkpoint')'''),
                {"id": cancel_first_id, "token": cancel_first_claim.worker_token,
                 "epoch": cancel_first_claim.worker_epoch}) is True
        async with engine.connect() as winner:
            winner_tx = await winner.begin()
            await _as_role(winner, "authenticated", owner)
            cancellation_request = (await winner.execute(text(
                f'SELECT * FROM "{schema}".request_chat_generation_cancel(:id)'
            ), {"id": cancel_first_id})).one()
            assert cancellation_request.state == "cancel_requested"
            blocked_finalize = await _start_competing_rpc(engine,
                f"cg_cancel_before_finalize_{uuid.uuid4().hex[:8]}",
                f'''SELECT "{schema}".finalize_chat_generation_worker(
                    :id,:token,:epoch,'completed','normal_finish','unsafe full response','[]'::jsonb,NULL)''',
                {"id": cancel_first_id, "token": cancel_first_claim.worker_token,
                 "epoch": cancel_first_claim.worker_epoch}, task_registry=competing_tasks)
            await winner_tx.commit()
            interrupted_id = await blocked_finalize
            assert interrupted_id is not None
        async with engine.begin() as connection:
            interrupted = (await connection.execute(text(f'''SELECT r.state,r.termination_reason,
                m.content,m.citations,m.generation_status,m.id,
                (SELECT count(*) FROM "{schema}".messages linked
                  WHERE linked.generation_id=r.generation_id)
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                  ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''),
                {"id": cancel_first_id})).one()
            assert interrupted == ("interrupted", "user_cancelled", "safe cancellation checkpoint",
                                   [], "interrupted", interrupted_id, 1)

        # Dispatcher terminalizers and retry/requeue RPCs cannot terminalize a
        # claimed run. Disconnect may request cancellation, after which only
        # the worker or stale recovery may finish it.
        dispatcher_id, dispatcher_claim = await _create_claimed_generation(engine, schema, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            dispatch_identity = (await connection.execute(text(f'''SELECT dispatch_token
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": dispatcher_id})).one()
            dispatch_token_after_claim = dispatch_identity[0]
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_dispatcher(
                :id,'running',:dispatch,'cancel',NULL)'''),
                {"id": dispatcher_id, "dispatch": dispatch_token_after_claim}) is None
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_dispatcher(
                :id,'running',:dispatch,'exhausted','exhausted')'''),
                {"id": dispatcher_id, "dispatch": dispatch_token_after_claim}) is None
            assert await connection.scalar(text(f'''SELECT "{schema}".fail_chat_generation_dispatch(
                :id,:dispatch,'late dispatch failure',5)'''),
                {"id": dispatcher_id, "dispatch": dispatch_token_after_claim}) == "stale"
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET disconnect_grace_started_at=now()-interval '16 seconds'
                WHERE generation_id=:id'''), {"id": dispatcher_id})
            assert await connection.scalar(text(f'''SELECT "{schema}".reconcile_chat_generation_disconnect(:id)'''),
                {"id": dispatcher_id}) == "cancel_requested"
            assert await connection.scalar(text(f'''SELECT "{schema}".requeue_expired_chat_generation_dispatches(100)''')) == 0
            dispatcher_state = (await connection.execute(text(f'''SELECT state,worker_token,worker_epoch,
                assistant_message_id,cancel_reason FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": dispatcher_id})).one()
            assert dispatcher_state == ("cancel_requested", dispatcher_claim.worker_token,
                dispatcher_claim.worker_epoch, None, "all_subscribers_disconnected")
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET worker_lease_expires_at=clock_timestamp()-interval '1 second'
                WHERE generation_id=:id'''), {"id": dispatcher_id})
            dispatcher_message_id = await connection.scalar(text(f'''SELECT "{schema}".recover_stale_chat_generation(
                :id,:token,:epoch)'''),
                {"id": dispatcher_id, "token": dispatcher_claim.worker_token,
                 "epoch": dispatcher_claim.worker_epoch})
            assert dispatcher_message_id is not None
            assert await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','late','late','[]'::jsonb,NULL)'''),
                {"id": dispatcher_id, "token": dispatcher_claim.worker_token,
                 "epoch": dispatcher_claim.worker_epoch}) is None

        # Subscriber lease operations serialize on the run row. One release does
        # not start grace while another subscriber remains; final release does.
        sub_generation = uuid.uuid4()
        sub_conversation = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, sub_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=sub_generation,
                conversation_id=sub_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            assert await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": sub_generation}) is not None

        subscriber_ids = [uuid.uuid4(), uuid.uuid4()]
        async def add_subscriber(subscriber_id):
            async with engine.begin() as connection:
                await _as_role(connection, "authenticated", owner)
                return await connection.scalar(text(f'''SELECT "{schema}".upsert_chat_generation_subscriber(
                    :generation_id,:subscriber_id,30)'''),
                    {"generation_id": sub_generation, "subscriber_id": subscriber_id})
        assert await asyncio.gather(*(add_subscriber(sid) for sid in subscriber_ids)) == [True, True]
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await connection.execute(text(f'''SELECT "{schema}".release_chat_generation_subscriber(:gid,:sid)'''),
                                     {"gid": sub_generation, "sid": subscriber_ids[0]})
            grace = await connection.scalar(text(f'''SELECT disconnect_grace_started_at
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''), {"id": sub_generation})
            assert grace is None
            await connection.execute(text(f'''SELECT "{schema}".release_chat_generation_subscriber(:gid,:sid)'''),
                                     {"gid": sub_generation, "sid": subscriber_ids[1]})
            grace = await connection.scalar(text(f'''SELECT disconnect_grace_started_at
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''), {"id": sub_generation})
            assert grace is not None
            await connection.execute(text(f'''SELECT "{schema}".upsert_chat_generation_subscriber(:gid,:sid,30)'''),
                                     {"gid": sub_generation, "sid": uuid.uuid4()})
            assert await connection.scalar(text(f'''SELECT disconnect_grace_started_at
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''), {"id": sub_generation}) is None
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_subscribers
                SET lease_expires_at=now()-interval '1 second' WHERE generation_id=:id'''),
                {"id": sub_generation})
            assert await connection.scalar(text(f'''SELECT "{schema}".reconcile_chat_generation_disconnect(:id)'''),
                                           {"id": sub_generation}) == "grace"
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET disconnect_grace_started_at=now()-interval '16 seconds' WHERE generation_id=:id'''),
                {"id": sub_generation})
            assert await connection.scalar(text(f'''SELECT "{schema}".reconcile_chat_generation_disconnect(:id)'''),
                                           {"id": sub_generation}) == "interrupted"
            disconnect_row = (await connection.execute(text(f'''SELECT state,cancel_reason,termination_reason
                FROM "{schema}".chat_generation_runs WHERE generation_id=:id'''),
                {"id": sub_generation})).one()
            assert disconnect_row == ("interrupted", "all_subscribers_disconnected", "client_disconnected")

        # Explicit Stop wins while a subscriber remains; finalization is still
        # fenced by the worker token and records user cancellation.
        stop_id = uuid.uuid4()
        stop_conversation = uuid.uuid4()
        stop_subscriber = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, stop_conversation, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await _create_generation(connection, schema, generation_id=stop_id,
                conversation_id=stop_conversation, user_id=owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            stop_dispatch = await connection.scalar(text(
                f'SELECT "{schema}".claim_chat_generation_dispatch(:id,30)'
            ), {"id": stop_id})
            stop_claim = (await connection.execute(text(
                f'SELECT * FROM "{schema}".claim_chat_generation_worker(:id,:dispatch,20)'
            ), {"id": stop_id, "dispatch": stop_dispatch})).one()
            assert await connection.scalar(text(f'''SELECT "{schema}".checkpoint_chat_generation(
                :id,:token,:epoch,1,'unsafe interim','unsafe interim','approved partial')'''),
                {"id": stop_id, "token": stop_claim.worker_token, "epoch": stop_claim.worker_epoch}) is True
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            assert await connection.scalar(text(f'''SELECT "{schema}".upsert_chat_generation_subscriber(:gid,:sid,30)'''),
                                           {"gid": stop_id, "sid": stop_subscriber}) is True
            stopped = (await connection.execute(text(f'SELECT * FROM "{schema}".request_chat_generation_cancel(:id)'),
                                                {"id": stop_id})).one()
            assert stopped.state == "cancel_requested"
            assert await connection.scalar(text(f'''SELECT count(*) FROM "{schema}".chat_generation_subscribers
                WHERE generation_id=:id AND lease_expires_at>now()'''), {"id": stop_id}) == 1
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            status_row = (await connection.execute(text(f'''SELECT * FROM
                "{schema}".heartbeat_chat_generation_worker_status(:id,:token,:epoch,30)'''), {
                    "id": stop_id, "token": stop_claim.worker_token,
                    "epoch": stop_claim.worker_epoch,
                })).one()
            assert status_row == ("cancel_requested", "user_requested")
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".heartbeat_chat_generation_worker_status(:id,:token,:epoch,30)'''), {
                    "id": stop_id, "token": uuid.uuid4(), "epoch": stop_claim.worker_epoch,
                })).first() is None
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".heartbeat_chat_generation_worker_status(:id,:token,:epoch,30)'''), {
                    "id": stop_id, "token": stop_claim.worker_token,
                    "epoch": stop_claim.worker_epoch - 1,
                })).first() is None
            stopped_message_id = await connection.scalar(text(f'''SELECT "{schema}".finalize_chat_generation_worker(
                :id,:token,:epoch,'completed','normal_finish','unvalidated full response',
                '[{{"url":"https://unvalidated.invalid"}}]'::jsonb,NULL)'''),
                {"id": stop_id, "token": stop_claim.worker_token, "epoch": stop_claim.worker_epoch})
            assert stopped_message_id is not None
        async with engine.begin() as connection:
            stopped_row = (await connection.execute(text(f'''SELECT r.state,r.termination_reason,m.generation_status,
                m.content,m.citations
                FROM "{schema}".chat_generation_runs r JOIN "{schema}".messages m
                  ON m.id=r.assistant_message_id WHERE r.generation_id=:id'''), {"id": stop_id})).one()
            assert stopped_row == ("interrupted", "user_cancelled", "interrupted", "approved partial", [])

        expired_status_id, expired_status_claim = await _create_claimed_generation(engine, schema, owner)
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            await connection.execute(text(f'''UPDATE "{schema}".chat_generation_runs
                SET worker_lease_expires_at=clock_timestamp()-interval '1 second'
                WHERE generation_id=:id'''), {"id": expired_status_id})
            assert (await connection.execute(text(f'''SELECT * FROM
                "{schema}".heartbeat_chat_generation_worker_status(:id,:token,:epoch,30)'''), {
                    "id": expired_status_id, "token": expired_status_claim.worker_token,
                    "epoch": expired_status_claim.worker_epoch,
                })).first() is None
            state_and_lease = (await connection.execute(text(f'''SELECT state,
                worker_lease_expires_at <= clock_timestamp() FROM "{schema}".chat_generation_runs
                WHERE generation_id=:id'''), {"id": expired_status_id})).one()
            assert state_and_lease == ("running", True)

        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            await connection.execute(text(f'DELETE FROM "{schema}".conversations WHERE id=:id'),
                                     {"id": stop_conversation})
        async with engine.begin() as connection:
            assert await connection.scalar(text(f'SELECT count(*) FROM "{schema}".chat_generation_runs WHERE generation_id=:id'),
                                           {"id": stop_id}) == 0
            assert await connection.scalar(text(f'SELECT count(*) FROM "{schema}".messages WHERE generation_id=:id'),
                                           {"id": stop_id}) == 0

        # Individual assistant deletion fails due to the deferred pointer FK;
        # deleting the initiating user message cascades run and assistant.
        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError):
                async with connection.begin_nested():
                    await connection.execute(text(f'DELETE FROM "{schema}".messages WHERE id=:id'), {"id": message_id})
                    await connection.exec_driver_sql("SET CONSTRAINTS ALL IMMEDIATE")

        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            user_message_id = await connection.scalar(text(f'SELECT user_message_id FROM "{schema}".chat_generation_runs WHERE generation_id=:id'), {"id": generation_id})
            await connection.execute(text(f'DELETE FROM "{schema}".messages WHERE id=:id'), {"id": user_message_id})
        async with engine.begin() as connection:
            assert await connection.scalar(text(f'SELECT count(*) FROM "{schema}".chat_generation_runs WHERE generation_id=:id'), {"id": generation_id}) == 0
            assert await connection.scalar(text(f'SELECT count(*) FROM "{schema}".messages WHERE generation_id=:id'), {"id": generation_id}) == 0

    finally:
        try:
            pending_tasks = set(competing_tasks)
            if acceptance_task is not None:
                pending_tasks.add(acceptance_task)
            for task in pending_tasks:
                if not task.done():
                    task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
        finally:
            try:
                if writer_tx is not None and writer_tx.is_active:
                    await writer_tx.rollback()
            finally:
                try:
                    if writer is not None:
                        await writer.close()
                finally:
                    try:
                        async with engine.begin() as connection:
                            await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                            assert await connection.scalar(text(
                                "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                            ), {"schema": schema}) is False
                    finally:
                        await engine.dispose()


@pytest.mark.asyncio
async def test_get_due_queued_chat_generations_rpc_isolation():
    """Verify get_due_queued_chat_generations access control and queue filtering in clean schema."""
    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run queue RPC integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_chat_queue_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    owner = uuid.uuid4()
    schema_created = False

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)

        # 1. Denied to anon and authenticated
        async with engine.begin() as connection:
            await _as_role(connection, "anon")
            with pytest.raises(DBAPIError) as anon_err:
                await connection.execute(text(f'SELECT * FROM "{schema}".get_due_queued_chat_generations(10)'))
            assert anon_err.value.orig.sqlstate == "42501"

        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as auth_err:
                await connection.execute(text(f'SELECT * FROM "{schema}".get_due_queued_chat_generations(10)'))
            assert auth_err.value.orig.sqlstate == "42501"

        # 2. Allowed to service_role: empty queue returns 0 rows
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            due = (await connection.execute(text(f'SELECT * FROM "{schema}".get_due_queued_chat_generations(10)'))).fetchall()
            assert len(due) == 0

            # 3. Queued and due generations are returned in order; not-due or non-queued excluded
            # Insert conversations as superuser/postgres so RLS grants are satisfied
        async with engine.begin() as connection:
            q_conv1, q_conv2, q_conv3, q_conv4 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            q_msg1, q_msg2, q_msg3, q_msg4 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            q_gen1, q_gen2, q_gen3, q_gen4 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

            await connection.execute(text(f'''INSERT INTO "{schema}".conversations(id, user_id) VALUES
                (:c1, :uid), (:c2, :uid), (:c3, :uid), (:c4, :uid)'''),
                {"c1": q_conv1, "c2": q_conv2, "c3": q_conv3, "c4": q_conv4, "uid": owner})
            await connection.execute(text(f'''INSERT INTO "{schema}".messages(id, conversation_id, role, content) VALUES
                (:m1, :c1, 'user', 'due 1'), (:m2, :c2, 'user', 'due 2'),
                (:m3, :c3, 'user', 'future'), (:m4, :c4, 'user', 'running')'''),
                {"m1": q_msg1, "c1": q_conv1, "m2": q_msg2, "c2": q_conv2,
                 "m3": q_msg3, "c3": q_conv3, "m4": q_msg4, "c4": q_conv4})
            await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_runs(
                generation_id, conversation_id, user_id, user_message_id, request_fingerprint, chat_mode,
                state, next_dispatch_at) VALUES
                (:g1, :c1, :uid, :m1, :fp1, 'detailed', 'queued', clock_timestamp() - interval '10 seconds'),
                (:g2, :c2, :uid, :m2, :fp2, 'detailed', 'queued', clock_timestamp() - interval '5 seconds'),
                (:g3, :c3, :uid, :m3, :fp3, 'detailed', 'queued', clock_timestamp() + interval '1 hour'),
                (:g4, :c4, :uid, :m4, :fp4, 'detailed', 'running', clock_timestamp() - interval '10 seconds')'''),
                {"g1": q_gen1, "c1": q_conv1, "m1": q_msg1, "fp1": uuid.uuid4().hex * 2,
                 "g2": q_gen2, "c2": q_conv2, "m2": q_msg2, "fp2": uuid.uuid4().hex * 2,
                 "g3": q_gen3, "c3": q_conv3, "m3": q_msg3, "fp3": uuid.uuid4().hex * 2,
                 "g4": q_gen4, "c4": q_conv4, "m4": q_msg4, "fp4": uuid.uuid4().hex * 2,
                 "uid": owner})

        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            due_rows = (await connection.execute(text(f'SELECT generation_id FROM "{schema}".get_due_queued_chat_generations(10)'))).scalars().all()
            assert due_rows == [q_gen1, q_gen2]

            # 4. Limit parameter bounds
            limit1 = (await connection.execute(text(f'SELECT generation_id FROM "{schema}".get_due_queued_chat_generations(1)'))).scalars().all()
            assert limit1 == [q_gen1]

            limit_null = (await connection.execute(text(f'SELECT generation_id FROM "{schema}".get_due_queued_chat_generations(NULL)'))).scalars().all()
            assert limit_null == [q_gen1, q_gen2]

            limit_neg = (await connection.execute(text(f'SELECT generation_id FROM "{schema}".get_due_queued_chat_generations(-5)'))).scalars().all()
            assert limit_neg == [q_gen1]

    finally:
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()


class _IsolatedQueueSession:
    """Run queue and stale recovery operations against a temporary test schema."""

    def __init__(self, engine, schema: str):
        self.engine = engine
        self.schema = schema
        self.connection = None
        self.transaction = None

    async def __aenter__(self):
        self.connection = await self.engine.connect()
        self.transaction = await self.connection.begin()
        await _as_role(self.connection, "service_role")
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        try:
            if self.transaction is not None and self.transaction.is_active:
                await self.transaction.rollback()
        finally:
            await self.connection.close()

    async def execute(self, statement, params=None):
        sql = str(statement).replace("public.", f'"{self.schema}".')
        return await self.connection.execute(text(sql), params or {})

    async def commit(self):
        await self.transaction.commit()


@pytest.mark.asyncio
async def test_recover_stale_running_workers_postgres_integration():
    """Verify recover_stale_running_workers against a real disposable PostgreSQL database."""
    from contextlib import asynccontextmanager
    from app.workers.chat_generation_queue import recover_stale_running_workers

    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run stale worker recovery integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_chat_stale_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    schema_created = False
    owner = uuid.uuid4()
    conv_id = uuid.uuid4()
    user_msg_id = uuid.uuid4()
    gen_id = uuid.uuid4()
    worker_token = uuid.uuid4()
    worker_epoch = 1

    @asynccontextmanager
    async def session_factory():
        session = _IsolatedQueueSession(engine, schema)
        async with session:
            yield session

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)
            await connection.execute(text(f'INSERT INTO "{schema}".conversations(id, user_id) VALUES (:cid, :uid)'),
                {"cid": conv_id, "uid": owner})
            await connection.execute(text(f'INSERT INTO "{schema}".messages(id, conversation_id, role, content) VALUES (:mid, :cid, \'user\', \'Question?\')'),
                {"mid": user_msg_id, "cid": conv_id})
            await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_runs(
                generation_id, conversation_id, user_id, user_message_id, request_fingerprint, chat_mode,
                state, worker_token, worker_epoch, worker_heartbeat_at, worker_lease_expires_at,
                next_dispatch_at) VALUES (
                :gid, :cid, :uid, :mid, :fp, 'detailed',
                'running', :wtoken, :wepoch, clock_timestamp() - interval '30 seconds',
                clock_timestamp() - interval '10 seconds', clock_timestamp())'''),
                {"gid": gen_id, "cid": conv_id, "uid": owner, "mid": user_msg_id,
                 "fp": uuid.uuid4().hex * 2, "wtoken": worker_token, "wepoch": worker_epoch})
            await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_private_checkpoints(
                generation_id, checkpoint_delta, checkpoint_seq, partial_content, safe_partial_content, worker_epoch)
                VALUES (:gid, 'delta', 1, 'Partial stream', 'Safe partial content before crash', :wepoch)'''),
                {"gid": gen_id, "wepoch": worker_epoch})

        # 1. Recover stale running worker
        recovered = await recover_stale_running_workers(session_factory=session_factory)
        assert recovered == 1

        # 2. Verify generation transitioned to interrupted, worker_token cleared, epoch incremented
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            run = (await connection.execute(text(
                f'SELECT state, worker_token, worker_epoch, termination_reason, assistant_message_id '
                f'FROM "{schema}".chat_generation_runs WHERE generation_id = :gid'
            ), {"gid": gen_id})).mappings().one()

            assert run["state"] == "interrupted"
            assert run["worker_token"] is None
            assert run["worker_epoch"] == worker_epoch + 1
            assert run["termination_reason"] == "worker_lost"
            assert run["assistant_message_id"] is not None

        # 3. Verify assistant message was created with safe partial content and interrupted status
        async with engine.begin() as connection:
            asst_msg = (await connection.execute(text(
                f'SELECT role, content, generation_status FROM "{schema}".messages WHERE id = :mid'
            ), {"mid": run["assistant_message_id"]})).mappings().one()

            assert asst_msg["role"] == "assistant"
            assert asst_msg["generation_status"] == "interrupted"
            assert asst_msg["content"] == "Safe partial content before crash"

        # 4. Verify old worker's heartbeat, checkpoint, and finalize calls are rejected by real RPCs
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            hb = await connection.scalar(text(
                f'SELECT "{schema}".heartbeat_chat_generation(:gid, :token, :epoch, 20)'
            ), {"gid": gen_id, "token": worker_token, "epoch": worker_epoch})
            assert hb is False

            cp = await connection.scalar(text(
                f'SELECT "{schema}".checkpoint_chat_generation(:gid, :token, :epoch, 2, \'delta\', \'partial\', \'safe\')'
            ), {"gid": gen_id, "token": worker_token, "epoch": worker_epoch})
            assert cp is False

            fin = await connection.scalar(text(
                f'SELECT "{schema}".finalize_chat_generation_worker(:gid, :token, :epoch, \'completed\', \'stop\', \'late\', \'[]\'::jsonb, NULL)'
            ), {"gid": gen_id, "token": worker_token, "epoch": worker_epoch})
            assert fin is None

        # 5. Verify a second recovery attempt is idempotent
        recovered_again = await recover_stale_running_workers(session_factory=session_factory)
        assert recovered_again == 0

        async with engine.begin() as connection:
            msg_count = await connection.scalar(text(
                f'SELECT count(*) FROM "{schema}".messages WHERE conversation_id = :cid AND role = \'assistant\''
            ), {"cid": conv_id})
            assert msg_count == 1

    finally:
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()


@pytest.mark.asyncio
async def test_recover_stale_running_workers_lease_renewal_postgres_integration():
    """Verify that if a worker renews its lease between candidate discovery and RPC execution, recovery aborts safely."""
    from contextlib import asynccontextmanager
    from app.workers.chat_generation_queue import fetch_stale_worker_candidates

    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run stale worker recovery integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_chat_stale_renew_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    schema_created = False
    owner = uuid.uuid4()
    conv_id = uuid.uuid4()
    user_msg_id = uuid.uuid4()
    gen_id = uuid.uuid4()
    worker_token = uuid.uuid4()
    worker_epoch = 1

    @asynccontextmanager
    async def session_factory():
        session = _IsolatedQueueSession(engine, schema)
        async with session:
            yield session

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)
            await connection.execute(text(f'INSERT INTO "{schema}".conversations(id, user_id) VALUES (:cid, :uid)'),
                {"cid": conv_id, "uid": owner})
            await connection.execute(text(f'INSERT INTO "{schema}".messages(id, conversation_id, role, content) VALUES (:mid, :cid, \'user\', \'hello\')'),
                {"mid": user_msg_id, "cid": conv_id})
            await connection.execute(text(f'''INSERT INTO "{schema}".chat_generation_runs(
                generation_id, conversation_id, user_id, user_message_id, request_fingerprint, chat_mode,
                state, worker_token, worker_epoch, worker_heartbeat_at, worker_lease_expires_at,
                next_dispatch_at) VALUES (
                :gid, :cid, :uid, :mid, :fp, 'detailed',
                'running', :wtoken, :wepoch, clock_timestamp() - interval '30 seconds',
                clock_timestamp() - interval '10 seconds', clock_timestamp())'''),
                {"gid": gen_id, "cid": conv_id, "uid": owner, "mid": user_msg_id,
                 "fp": uuid.uuid4().hex * 2, "wtoken": worker_token, "wepoch": worker_epoch})

        # 1. Discover as candidate while lease is expired
        candidates = await fetch_stale_worker_candidates(session_factory=session_factory)
        assert len(candidates) == 1
        assert candidates[0][0] == gen_id

        # 2. Worker heartbeat / renews lease before recovery RPC runs
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            await connection.execute(text(
                f'UPDATE "{schema}".chat_generation_runs '
                f'SET worker_lease_expires_at = clock_timestamp() + interval \'60 seconds\', '
                f'    worker_heartbeat_at = clock_timestamp() '
                f'WHERE generation_id = :gid'
            ), {"gid": gen_id})

        # 3. Invoke recovery RPC with the candidate tuple discovered before renewal
        async with session_factory() as db:
            result = await db.execute(text(
                f'SELECT "{schema}".recover_stale_chat_generation(:gid, :token, :epoch) AS message_id'
            ), {"gid": str(gen_id), "token": str(worker_token), "epoch": worker_epoch})
            row = result.mappings().fetchone()
            await db.commit()

        # Recovery returns NULL because lease is active again
        assert row["message_id"] is None

        # 4. Verify run remains running with active worker token
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            run = (await connection.execute(text(
                f'SELECT state, worker_token, worker_epoch FROM "{schema}".chat_generation_runs WHERE generation_id = :gid'
            ), {"gid": gen_id})).mappings().one()
            assert run["state"] == "running"
            assert run["worker_token"] == worker_token
            assert run["worker_epoch"] == worker_epoch

    finally:
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()


class _IsolatedAcceptanceSession:
    """Service-role session bound to a verified user that targets an isolated PG schema."""

    def __init__(self, engine, schema: str, verified_user_id: uuid.UUID):
        from app.db.session import _ServiceRoleSyncSession

        self.engine = engine
        self.schema = schema
        self.sync_session = _ServiceRoleSyncSession()
        self.sync_session.info["_backend_service_role_session"] = True
        self.sync_session.info["_verified_user_id"] = verified_user_id
        self.connection = None
        self.transaction = None

    async def __aenter__(self):
        self.connection = await self.engine.connect()
        self.transaction = await self.connection.begin()
        await _as_role(self.connection, "service_role")
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        try:
            if self.transaction is not None and self.transaction.is_active:
                await self.transaction.rollback()
        finally:
            await self.connection.close()

    async def execute(self, statement, params=None):
        sql = str(statement).replace(
            "public.create_chat_generation_with_snapshot",
            f'"{self.schema}".create_chat_generation_with_snapshot',
        ).replace(
            "public.create_direct_chat_reply_messages",
            f'"{self.schema}".create_direct_chat_reply_messages',
        )
        return await self.connection.execute(text(sql), params or {})

    async def commit(self):
        await self.transaction.commit()

    async def rollback(self):
        if self.transaction is not None and self.transaction.is_active:
            await self.transaction.rollback()


@pytest.mark.asyncio
async def test_document_selection_acceptance_postgres_rpc_integration():
    """C1 PostgreSQL RPC integration: explicit, filename, history, filename-override, and mismatch rejection."""
    from types import SimpleNamespace
    from app.core.security import AuthenticatedUser
    from app.llm import MockLLMProvider
    from app.services import chat_generation_context as ctx

    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run document selection RPC integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_chat_docsel_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    schema_created = False
    owner = uuid.uuid4()
    user = AuthenticatedUser(id=owner)
    ws_id = uuid.uuid4()
    doc1_id = uuid.uuid4()
    doc2_id = uuid.uuid4()
    chunk1_id = uuid.uuid4()
    chunk2_id = uuid.uuid4()
    provider = MockLLMProvider()

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)
            await connection.execute(
                text(f'INSERT INTO "{schema}".workspaces(id, user_id) VALUES (:wid, :uid)'),
                {"wid": ws_id, "uid": owner},
            )
            await connection.execute(
                text(f'INSERT INTO "{schema}".documents(id, workspace_id, user_id, original_filename) VALUES (:id, :wid, :uid, :name)'),
                {"id": doc1_id, "wid": ws_id, "uid": owner, "name": "Syllabus.pdf"},
            )
            await connection.execute(
                text(f'INSERT INTO "{schema}".documents(id, workspace_id, user_id, original_filename) VALUES (:id, :wid, :uid, :name)'),
                {"id": doc2_id, "wid": ws_id, "uid": owner, "name": "Notes.pdf"},
            )
            await connection.execute(
                text(f'''INSERT INTO "{schema}".document_chunks(
                    id, document_id, workspace_id, user_id, content, page_number_start, page_number_end, token_count
                ) VALUES (:id, :did, :wid, :uid, :content, 1, 1, 10)'''),
                {"id": chunk1_id, "did": doc1_id, "wid": ws_id, "uid": owner, "content": "Exam is on Friday."},
            )
            await connection.execute(
                text(f'''INSERT INTO "{schema}".document_chunks(
                    id, document_id, workspace_id, user_id, content, page_number_start, page_number_end, token_count
                ) VALUES (:id, :did, :wid, :uid, :content, 1, 1, 10)'''),
                {"id": chunk2_id, "did": doc2_id, "wid": ws_id, "uid": owner, "content": "Lecture notes."},
            )

        async def _new_conv() -> uuid.UUID:
            cid = uuid.uuid4()
            async with engine.begin() as connection:
                await _insert_conversation(connection, schema, cid, owner, ws_id)
            return cid

        def _build_doc_snapshot(query: str, *, doc_id, active_id, resolved_id, resolution_kind: str):
            selected_ids = ctx._resolve_selected_document_ids(
                document_id=doc_id, active_document_id=active_id,
            )
            raw = {
                "original_request": query,
                "normalized_mode": "Detailed Guidance",
                "workspace_id": str(ws_id),
                "selected_document_ids": selected_ids,
                "history": [],
                "resolved_document_references": {
                    "document_id": str(resolved_id) if resolved_id else None,
                    "resolution": resolution_kind,
                },
                "generation_path": "document",
                "system_instruction": "Answer from evidence.",
                "prompt_plan": [{
                    "stage": "final", "prompt": "Evidence prompt", "max_output_tokens": 1024,
                    "source_indices": [1], "group_index": None, "estimated_input_tokens": None,
                }],
                "evidence": [{
                    "source_index": 1, "document_id": str(doc1_id), "document_name": "Syllabus.pdf",
                    "chunk_id": str(chunk1_id), "page_start": 1, "page_end": 1,
                    "content": "Exam is on Friday.", "token_count": 10, "retrieval_rank": 1,
                }],
                "routing_decisions": {"route": "FAST", "evidence_sufficient": True},
                "citation_sources": [{
                    "source_index": 1, "document_id": str(doc1_id), "document_name": "Syllabus.pdf",
                    "chunk_id": str(chunk1_id), "page_start": 1, "page_end": 1,
                }],
                "web_results": [],
                "solver_output": None,
                "whole_document_source_chunks": [],
                "whole_document_summary_plan": None,
            }
            prepared = ctx.prepare_snapshot(raw, provider=provider)
            fp = ctx.request_fingerprint(
                content=query, mode="Detailed Guidance", workspace_id=ws_id,
                document_id=doc_id, active_document_id=active_id,
            )
            return prepared, fp

        # 1. Explicit document selection
        c1 = await _new_conv()
        prep1, fp1 = _build_doc_snapshot("When is the exam?", doc_id=doc1_id, active_id=None, resolved_id=doc1_id, resolution_kind="explicit")
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            res1 = await ctx.accept_generation_snapshot(
                db, generation_id=uuid.uuid4(), conversation_id=c1, current_user=user,
                expected_conversation_version=0, fingerprint=fp1, content="When is the exam?",
                normalized_mode="Detailed Guidance", workspace_id=ws_id,
                document_id=doc1_id, active_document_id=None, prepared=prep1,
                resolved_document_id=doc1_id,
            )
            assert res1["state"] == "queued"

        # 2. Filename resolution with both request IDs null
        c2 = await _new_conv()
        prep2, fp2 = _build_doc_snapshot("Check Syllabus.pdf for exam date", doc_id=None, active_id=None, resolved_id=doc1_id, resolution_kind="filename")
        assert prep2.payload["selected_document_ids"] == []
        assert prep2.payload["resolved_document_references"]["document_id"] == str(doc1_id)
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            res2 = await ctx.accept_generation_snapshot(
                db, generation_id=uuid.uuid4(), conversation_id=c2, current_user=user,
                expected_conversation_version=0, fingerprint=fp2, content="Check Syllabus.pdf for exam date",
                normalized_mode="Detailed Guidance", workspace_id=ws_id,
                document_id=None, active_document_id=None, prepared=prep2,
                resolved_document_id=doc1_id,
            )
            assert res2["state"] == "queued"

        # 3. History-based implicit resolution with both request IDs null
        c3 = await _new_conv()
        prep3, fp3 = _build_doc_snapshot("Explain more from this document", doc_id=None, active_id=None, resolved_id=doc1_id, resolution_kind="history")
        assert prep3.payload["selected_document_ids"] == []
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            res3 = await ctx.accept_generation_snapshot(
                db, generation_id=uuid.uuid4(), conversation_id=c3, current_user=user,
                expected_conversation_version=0, fingerprint=fp3, content="Explain more from this document",
                normalized_mode="Detailed Guidance", workspace_id=ws_id,
                document_id=None, active_document_id=None, prepared=prep3,
                resolved_document_id=doc1_id,
            )
            assert res3["state"] == "queued"

        # 4. Filename resolution overriding a different active document (including whole-document summary!)
        c4 = await _new_conv()
        doc1_obj = SimpleNamespace(id=doc1_id, original_filename="Syllabus.pdf")
        chunk1_obj = SimpleNamespace(
            id=chunk1_id, document_id=doc1_id, workspace_id=ws_id, user_id=owner,
            chunk_index=0, page_number_start=1, page_number_end=1,
            content="Exam is on Friday.", token_count=10,
        )
        sum_query = "Summarize Syllabus.pdf"
        sum_fields = ctx.build_whole_document_summary_snapshot_fields([chunk1_obj], doc1_obj, sum_query, provider)
        sum_raw = {
            "original_request": sum_query,
            "normalized_mode": "Detailed Guidance",
            "workspace_id": str(ws_id),
            "selected_document_ids": [str(doc2_id)],
            "history": [],
            "resolved_document_references": {"document_id": str(doc1_id), "resolution": "filename"},
            "generation_path": "whole_document_summary",
            "system_instruction": sum_fields["system_instruction"],
            "prompt_plan": sum_fields["prompt_plan"],
            "evidence": sum_fields["evidence"],
            "routing_decisions": {"route": "WHOLE_DOCUMENT_SUMMARY", "evidence_sufficient": True},
            "citation_sources": sum_fields["citation_sources"],
            "web_results": [],
            "solver_output": None,
            "whole_document_source_chunks": sum_fields["whole_document_source_chunks"],
            "whole_document_summary_plan": sum_fields["whole_document_summary_plan"],
        }
        prep4 = ctx.prepare_snapshot(sum_raw, provider=provider)
        fp4 = ctx.request_fingerprint(
            content=sum_query, mode="Detailed Guidance", workspace_id=ws_id,
            document_id=None, active_document_id=doc2_id,
        )
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            res4 = await ctx.accept_generation_snapshot(
                db, generation_id=uuid.uuid4(), conversation_id=c4, current_user=user,
                expected_conversation_version=0, fingerprint=fp4, content=sum_query,
                normalized_mode="Detailed Guidance", workspace_id=ws_id,
                document_id=None, active_document_id=doc2_id, prepared=prep4,
                resolved_document_id=doc1_id,
            )
            assert res4["state"] == "queued"

        # 5. Genuine mismatch rejection (Python guard AND direct PostgreSQL RPC enforcement)
        c5 = await _new_conv()
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            with pytest.raises(ctx.SnapshotPreparationError, match="document selection"):
                await ctx.accept_generation_snapshot(
                    db, generation_id=uuid.uuid4(), conversation_id=c5, current_user=user,
                    expected_conversation_version=0, fingerprint=fp2, content="Check Syllabus.pdf for exam date",
                    normalized_mode="Detailed Guidance", workspace_id=ws_id,
                    document_id=None, active_document_id=None, prepared=prep2,
                    resolved_document_id=doc2_id,
                )

        # Direct SQL RPC must also reject a snapshot whose selected_document_ids disagrees with request IDs
        tampered = dict(prep2.payload)
        tampered["selected_document_ids"] = [str(doc1_id)]
        tampered_canonical = ctx.canonical_json_bytes(tampered).decode("utf-8")
        tampered_hash = hashlib.sha256(tampered_canonical.encode("utf-8")).hexdigest()
        canonical_req = ctx.canonical_json_bytes(ctx.canonical_request(
            content="Check Syllabus.pdf for exam date", mode="Detailed Guidance",
            workspace_id=ws_id, document_id=None, active_document_id=None,
        )).decode("utf-8")
        async with engine.begin() as connection:
            await _as_role(connection, "service_role", owner)
            with pytest.raises(DBAPIError) as exc_info:
                await connection.execute(text(f"""
                    SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                        :gid, :cid, :uid, 0, :fp, :content, :mode, :wid, NULL, NULL,
                        2::smallint, CAST(:snap AS jsonb), :chash, :csnap, :creq
                    )
                """), {
                    "gid": uuid.uuid4(), "cid": c5, "uid": owner, "fp": fp2,
                    "content": "Check Syllabus.pdf for exam date", "mode": "Detailed Guidance",
                    "wid": ws_id, "snap": tampered_canonical, "chash": tampered_hash,
                    "csnap": tampered_canonical, "creq": canonical_req,
                })
            assert exc_info.value.orig.sqlstate == "22023"
            assert "snapshot document selection does not match" in str(exc_info.value)

    finally:
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()


@pytest.mark.asyncio
async def test_multi_call_whole_document_summary_checkpoint_sequence_postgres_integration(monkeypatch):
    """C2 PostgreSQL RPC integration: multi-call map/reduce summary persists monotonic checkpoints and completes."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from app.core.config import settings
    from app.core.security import AuthenticatedUser
    from app.llm import MockLLMProvider
    from app.llm.base import GenerationOutcome, GenerationTerminal, GenerationUsage, TextDelta
    from app.services import chat_generation_context as ctx
    from app.services.chat_generation_worker import ChatGenerationWorker

    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run multi-call checkpoint integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET", 4000)

    schema = f"codex_chat_multicall_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=5, max_overflow=2)
    schema_created = False
    owner = uuid.uuid4()
    user = AuthenticatedUser(id=owner)
    ws_id = uuid.uuid4()
    conv_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    gen_id = uuid.uuid4()

    chunk_specs = [
        (uuid.uuid4(), idx, idx + 1, f"Section {idx} key fact. " + "fact " * 2200, 2210)
        for idx in range(3)
    ]

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)
            await connection.execute(
                text(f'INSERT INTO "{schema}".workspaces(id, user_id) VALUES (:wid, :uid)'),
                {"wid": ws_id, "uid": owner},
            )
            await _insert_conversation(connection, schema, conv_id, owner, ws_id)
            await connection.execute(
                text(f'INSERT INTO "{schema}".documents(id, workspace_id, user_id, original_filename) VALUES (:id, :wid, :uid, :name)'),
                {"id": doc_id, "wid": ws_id, "uid": owner, "name": "LargeNotes.pdf"},
            )
            for cid, cidx, page, content, tok in chunk_specs:
                await connection.execute(
                    text(f'''INSERT INTO "{schema}".document_chunks(
                        id, document_id, workspace_id, user_id, content, page_number_start, page_number_end, token_count
                    ) VALUES (:id, :did, :wid, :uid, :content, :page, :page, :tok)'''),
                    {"id": cid, "did": doc_id, "wid": ws_id, "uid": owner, "content": content, "page": page, "tok": tok},
                )

        doc_obj = SimpleNamespace(id=doc_id, original_filename="LargeNotes.pdf")
        chunk_objs = [
            SimpleNamespace(
                id=cid, document_id=doc_id, workspace_id=ws_id, user_id=owner,
                chunk_index=cidx, page_number_start=page, page_number_end=page,
                content=content, token_count=tok,
            )
            for cid, cidx, page, content, tok in chunk_specs
        ]
        query = "Summarize LargeNotes.pdf"
        sum_fields = ctx.build_whole_document_summary_snapshot_fields(chunk_objs, doc_obj, query, MockLLMProvider())
        assert len(sum_fields["prompt_plan"]) == 3  # 3 map calls + 1 final reduction = 4 LLM calls

        raw_snapshot = {
            "original_request": query,
            "normalized_mode": "Detailed Guidance",
            "workspace_id": str(ws_id),
            "selected_document_ids": [],
            "history": [],
            "resolved_document_references": {"document_id": str(doc_id), "resolution": "filename"},
            "generation_path": "whole_document_summary",
            "system_instruction": sum_fields["system_instruction"],
            "prompt_plan": sum_fields["prompt_plan"],
            "evidence": sum_fields["evidence"],
            "routing_decisions": {"route": "WHOLE_DOCUMENT_SUMMARY", "evidence_sufficient": True},
            "citation_sources": sum_fields["citation_sources"],
            "web_results": [],
            "solver_output": None,
            "whole_document_source_chunks": sum_fields["whole_document_source_chunks"],
            "whole_document_summary_plan": sum_fields["whole_document_summary_plan"],
        }
        prepared = ctx.prepare_snapshot(raw_snapshot, provider=MockLLMProvider())
        fp = ctx.request_fingerprint(
            content=query, mode="Detailed Guidance", workspace_id=ws_id,
            document_id=None, active_document_id=None,
        )

        # 1. Accept via real PostgreSQL create_chat_generation_with_snapshot RPC
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            accepted = await ctx.accept_generation_snapshot(
                db, generation_id=gen_id, conversation_id=conv_id, current_user=user,
                expected_conversation_version=0, fingerprint=fp, content=query,
                normalized_mode="Detailed Guidance", workspace_id=ws_id,
                document_id=None, active_document_id=None, prepared=prepared,
                resolved_document_id=doc_id,
            )
            assert accepted["state"] == "queued"

        # 2. Claim dispatch via real PostgreSQL claim_chat_generation_dispatch RPC
        async with engine.begin() as connection:
            await _as_role(connection, "service_role")
            dispatch_token = await connection.scalar(
                text(f'SELECT "{schema}".claim_chat_generation_dispatch(:gid, 30)'),
                {"gid": gen_id},
            )
            assert dispatch_token is not None

        # 3. Run real ChatGenerationWorker with 4 consecutive calls (3 map + 1 final reduction),
        #    each emitting 2 TextDeltas => 8 checkpoints persisted via real PostgreSQL RPC.
        observed_checkpoints: list[dict] = []
        observed_statements: list[str] = []
        observed_identities: list[tuple] = []

        @asynccontextmanager
        async def worker_session_factory():
            session = _IsolatedWorkerSession(
                engine, schema, observed_checkpoints, observed_statements, observed_identities,
            )
            async with session:
                yield session

        call_counter = {"n": 0}

        class MultiCallSummaryProvider:
            async def generate_events(self, prompt, system_instruction=None, max_output_tokens=512):
                call_counter["n"] += 1
                idx = call_counter["n"]
                if idx <= 3:
                    yield TextDelta(f"Map {idx} part A. ")
                    yield TextDelta(f"Key point [Source {idx}].")
                    yield GenerationTerminal(
                        status=GenerationOutcome.COMPLETED, finish_reason="STOP", candidate_count=1,
                        usage=GenerationUsage(input_tokens=400, output_tokens=20, total_tokens=420),
                    )
                else:
                    yield TextDelta("Combined summary covering [Source 1], ")
                    yield TextDelta("[Source 2], and [Source 3].")
                    yield GenerationTerminal(
                        status=GenerationOutcome.COMPLETED, finish_reason="STOP", candidate_count=1,
                        usage=GenerationUsage(input_tokens=600, output_tokens=30, total_tokens=630),
                    )

        worker = ChatGenerationWorker(
            session_factory=worker_session_factory,
            provider_factory=lambda _cfg: MultiCallSummaryProvider(),
            heartbeat_seconds=60.0,
        )
        message_id = await worker.run(gen_id, dispatch_token)

        # 4. Verify monotonic checkpoint persistence across all 4 LLM calls
        assert message_id is not None
        assert call_counter["n"] == 4
        assert [cp["checkpoint_seq"] for cp in observed_checkpoints] == [1, 2, 3, 4, 5, 6, 7, 8]

        # 5. Verify final database state (completed, no false lease-loss/interrupted, valid citations & metadata)
        async with engine.begin() as connection:
            run = (await connection.execute(text(
                f'SELECT state, termination_reason, assistant_message_id '
                f'FROM "{schema}".chat_generation_runs WHERE generation_id = :gid'
            ), {"gid": gen_id})).mappings().one()
            assert run["state"] == "completed"
            assert run["termination_reason"] == "generation_complete"
            assert str(run["assistant_message_id"]) == message_id

            msg = (await connection.execute(text(
                f'SELECT content, citations, generation_status, generation_metadata '
                f'FROM "{schema}".messages WHERE id = :mid'
            ), {"mid": run["assistant_message_id"]})).mappings().one()
            assert msg["generation_status"] == "completed"
            assert "[Doc: LargeNotes.pdf, p. 1]" in msg["content"]
            assert "[Doc: LargeNotes.pdf, p. 2]" in msg["content"]
            assert "[Doc: LargeNotes.pdf, p. 3]" in msg["content"]
            assert len(msg["citations"]) == 3
            assert msg["generation_metadata"]["calls"] == 4
            assert msg["generation_metadata"]["summary"]["chunks_processed"] == 3
            assert msg["generation_metadata"]["summary"]["generation_complete"] is True
            assert msg["generation_metadata"]["summary"]["summary_returned"] is True

    finally:
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()


@pytest.mark.asyncio
async def test_direct_reply_atomic_rpc_serialization_and_rollback_postgres_integration():
    """M-1 PostgreSQL RPC integration: conversation-row serialization, active-run fencing, and atomic rollback."""
    from app.core.security import AuthenticatedUser
    from app.schemas.message import MessageCreate
    from app.services.conversation_service import (
        ActiveGenerationConflictError,
        ConversationService,
    )

    database_url = os.environ.get("RLS_TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("Set RLS_TEST_DATABASE_URL to run direct reply serialization integration")
    _validate_rls_test_target(
        database_url,
        os.environ.get("RLS_TEST_DATABASE_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_PROJECT_CONFIRMATION", "").strip(),
        os.environ.get("RLS_TEST_DATABASE_ACKNOWLEDGE_DISPOSABLE", "").strip(),
    )

    schema = f"codex_chat_direct_{uuid.uuid4().hex}"
    migration_dir = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    engine = create_async_engine(database_url, pool_size=6, max_overflow=2)
    schema_created = False
    owner = uuid.uuid4()
    other_user = uuid.uuid4()
    user = AuthenticatedUser(id=owner)
    other = AuthenticatedUser(id=other_user)
    competing_tasks: set[asyncio.Task] = set()

    def _snapshot_args(conv_id: uuid.UUID, expected_version: int, content: str):
        snap = _generation_snapshot(content)
        canonical_snap = json.dumps(snap, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        req = {
            "content": content, "mode": "Detailed Guidance",
            "workspace_id": None, "document_id": None, "active_document_id": None,
        }
        canonical_req = json.dumps(req, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return {
            "gid": uuid.uuid4(),
            "cid": conv_id,
            "uid": owner,
            "ver": expected_version,
            "fp": hashlib.sha256(canonical_req.encode("utf-8")).hexdigest(),
            "content": content,
            "mode": "Detailed Guidance",
            "snap": canonical_snap,
            "chash": hashlib.sha256(canonical_snap.encode("utf-8")).hexdigest(),
            "csnap": canonical_snap,
            "creq": canonical_req,
        }

    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            schema_created = True
            await _install_worker_integration_schema(connection, schema, migration_dir)

        # 0. Security boundary: authenticated cannot execute RPC; service_role rejects non-owner.
        c_auth = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, c_auth, owner)

        async with engine.begin() as connection:
            await _as_role(connection, "authenticated", owner)
            with pytest.raises(DBAPIError) as auth_denied:
                async with connection.begin_nested():
                    await connection.execute(
                        text(f'''SELECT * FROM "{schema}".create_direct_chat_reply_messages(
                            :cid, :uid, 'Question', 'Clarification', '[]'::jsonb, 'completed', NULL
                        )'''),
                        {"cid": c_auth, "uid": owner},
                    )
            assert auth_denied.value.orig.sqlstate == "42501"

        async with _IsolatedAcceptanceSession(engine, schema, other_user) as db:
            denied = await ConversationService.create_direct_reply_message_pair(
                service_db=db,
                conversation_id=c_auth,
                current_user=other,
                user_data=MessageCreate(role="user", content="Unauthorized question"),
                assistant_data=MessageCreate(role="assistant", content="Nope", citations=[]),
                assistant_generation_status="completed",
            )
            assert denied is None

        # 1. Direct reply acquires conversation FOR UPDATE first; concurrent generation acceptance blocks and serializes.
        c_direct_first = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, c_direct_first, owner)

        stale_args = _snapshot_args(c_direct_first, 0, "Competing snapshot request")
        async with engine.connect() as conn_a:
            tx_a = await conn_a.begin()
            try:
                await _as_role(conn_a, "service_role", owner)
                direct_row = (await conn_a.execute(
                    text(f'''SELECT user_message_id, assistant_message_id
                             FROM "{schema}".create_direct_chat_reply_messages(
                                 :cid, :uid, :ucontent, :acontent, '[]'::jsonb, 'completed', NULL
                             )'''),
                    {
                        "cid": c_direct_first, "uid": owner,
                        "ucontent": "Explain page 5",
                        "acontent": "Which document do you mean?",
                    },
                )).mappings().one()

                # Start competing snapshot acceptance on Connection B; prove it blocks on the conversation lock.
                competing_accept = await _start_competing_rpc(
                    engine,
                    f"c237_accept_waits_{uuid.uuid4().hex[:8]}",
                    f'''SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                        :gid, :cid, :uid, :ver, :fp, :content, :mode,
                        NULL, NULL, NULL, 2::smallint,
                        CAST(:snap AS jsonb), :chash, :csnap, :creq
                    )''',
                    stale_args,
                    role="service_role",
                    user_id=owner,
                    task_registry=competing_tasks,
                )
                assert not competing_accept.done()
                await tx_a.commit()
            except BaseException:
                if tx_a.is_active:
                    await tx_a.rollback()
                raise

        # Once Connection A commits, Connection B sees conversation_version=2 != 0 and raises 40001.
        with pytest.raises(DBAPIError) as stale_exc:
            await competing_accept
        assert stale_exc.value.orig.sqlstate == "40001"

        async with engine.begin() as connection:
            ver = await connection.scalar(
                text(f'SELECT conversation_version FROM "{schema}".conversations WHERE id = :cid'),
                {"cid": c_direct_first},
            )
            assert ver == 2
            msgs = (await connection.execute(
                text(f'''SELECT id, role, content, generation_status, created_at
                         FROM "{schema}".messages
                        WHERE conversation_id = :cid
                        ORDER BY created_at ASC'''),
                {"cid": c_direct_first},
            )).mappings().all()
            assert len(msgs) == 2
            assert msgs[0]["id"] == direct_row["user_message_id"]
            assert msgs[0]["role"] == "user"
            assert msgs[1]["id"] == direct_row["assistant_message_id"]
            assert msgs[1]["role"] == "assistant"
            assert msgs[1]["generation_status"] == "completed"
            assert msgs[0]["created_at"] < msgs[1]["created_at"]
            run_count = await connection.scalar(
                text(f'SELECT count(*) FROM "{schema}".chat_generation_runs WHERE conversation_id = :cid'),
                {"cid": c_direct_first},
            )
            assert run_count == 0

        # A fresh snapshot prepared with the post-direct-reply version (2) succeeds cleanly.
        fresh_args = _snapshot_args(c_direct_first, 2, "Follow-up after clarification")
        async with engine.begin() as connection:
            await _as_role(connection, "service_role", owner)
            accepted = (await connection.execute(
                text(f'''SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                    :gid, :cid, :uid, :ver, :fp, :content, :mode,
                    NULL, NULL, NULL, 2::smallint,
                    CAST(:snap AS jsonb), :chash, :csnap, :creq
                )'''),
                fresh_args,
            )).mappings().one()
            assert accepted["state"] == "queued"

        # 2. Generation acceptance acquires conversation FOR UPDATE first; concurrent direct reply blocks then rejects PZ001.
        c_accept_first = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, c_accept_first, owner)

        accept_args = _snapshot_args(c_accept_first, 0, "Long async generation")
        async with engine.connect() as conn_a:
            tx_a = await conn_a.begin()
            try:
                await _as_role(conn_a, "service_role", owner)
                await conn_a.execute(
                    text(f'''SELECT * FROM "{schema}".create_chat_generation_with_snapshot(
                        :gid, :cid, :uid, :ver, :fp, :content, :mode,
                        NULL, NULL, NULL, 2::smallint,
                        CAST(:snap AS jsonb), :chash, :csnap, :creq
                    )'''),
                    accept_args,
                )

                # Start competing direct reply on Connection B; prove it blocks on the conversation lock.
                competing_direct = await _start_competing_rpc(
                    engine,
                    f"c237_direct_waits_{uuid.uuid4().hex[:8]}",
                    f'''SELECT user_message_id, assistant_message_id
                        FROM "{schema}".create_direct_chat_reply_messages(
                            :cid, :uid, 'Direct while running', 'Clarification',
                            '[]'::jsonb, 'completed', NULL
                        )''',
                    {"cid": c_accept_first, "uid": owner},
                    role="service_role",
                    user_id=owner,
                    task_registry=competing_tasks,
                )
                assert not competing_direct.done()
                await tx_a.commit()
            except BaseException:
                if tx_a.is_active:
                    await tx_a.rollback()
                raise

        with pytest.raises(DBAPIError) as conflict_exc:
            await competing_direct
        _assert_active_generation_conflict(conflict_exc.value)

        # Verify Python service also translates PZ001 into ActiveGenerationConflictError.
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            with pytest.raises(ActiveGenerationConflictError):
                await ConversationService.create_direct_reply_message_pair(
                    service_db=db,
                    conversation_id=c_accept_first,
                    current_user=user,
                    user_data=MessageCreate(role="user", content="Another direct question"),
                    assistant_data=MessageCreate(role="assistant", content="Clarification", citations=[]),
                    assistant_generation_status="completed",
                )

        async with engine.begin() as connection:
            msg_count = await connection.scalar(
                text(f'SELECT count(*) FROM "{schema}".messages WHERE conversation_id = :cid'),
                {"cid": c_accept_first},
            )
            assert msg_count == 1  # Only the accepted generation's user message exists.

        # 3. Failed assistant insertion atomically rolls back the user insertion and version bump.
        c_rollback = uuid.uuid4()
        async with engine.begin() as connection:
            await _insert_conversation(connection, schema, c_rollback, owner)
            await connection.exec_driver_sql(f'''CREATE FUNCTION "{schema}".reject_assistant_direct_insert()
                RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
                    IF NEW.role = 'assistant' THEN
                        RAISE EXCEPTION 'forced assistant insert failure' USING ERRCODE = 'P0001';
                    END IF;
                    RETURN NEW;
                END $$''')
            await connection.exec_driver_sql(f'''CREATE TRIGGER reject_assistant_direct_insert_trg
                BEFORE INSERT ON "{schema}".messages
                FOR EACH ROW EXECUTE FUNCTION "{schema}".reject_assistant_direct_insert()''')

        try:
            async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
                with pytest.raises(DBAPIError) as forced_exc:
                    await ConversationService.create_direct_reply_message_pair(
                        service_db=db,
                        conversation_id=c_rollback,
                        current_user=user,
                        user_data=MessageCreate(role="user", content="Will roll back"),
                        assistant_data=MessageCreate(role="assistant", content="Fails on insert", citations=[]),
                        assistant_generation_status="failed",
                        assistant_generation_metadata={"error_type": "WebSearchError"},
                    )
                assert forced_exc.value.orig.sqlstate == "P0001"
        finally:
            async with engine.begin() as connection:
                await connection.exec_driver_sql(
                    f'DROP TRIGGER IF EXISTS reject_assistant_direct_insert_trg ON "{schema}".messages'
                )
                await connection.exec_driver_sql(
                    f'DROP FUNCTION IF EXISTS "{schema}".reject_assistant_direct_insert()'
                )

        async with engine.begin() as connection:
            rolled_back = (await connection.execute(
                text(f'''SELECT
                    (SELECT count(*) FROM "{schema}".messages WHERE conversation_id = :cid),
                    (SELECT conversation_version FROM "{schema}".conversations WHERE id = :cid)'''),
                {"cid": c_rollback},
            )).one()
            assert rolled_back == (0, 0)

        # 4. Normal direct failure-path reply persists failed status + metadata via ConversationService.
        async with _IsolatedAcceptanceSession(engine, schema, owner) as db:
            pair = await ConversationService.create_direct_reply_message_pair(
                service_db=db,
                conversation_id=c_rollback,
                current_user=user,
                user_data=MessageCreate(role="user", content="Search latest news"),
                assistant_data=MessageCreate(role="assistant", content="Web search failed.", citations=[]),
                assistant_generation_status="failed",
                assistant_generation_metadata={"error_type": "WebSearchError"},
            )
            assert pair is not None
            u_msg, a_msg = pair
            assert a_msg.generation_status == "failed"
            assert a_msg.generation_metadata == {"error_type": "WebSearchError"}

        async with engine.begin() as connection:
            stored = (await connection.execute(
                text(f'''SELECT role, content, generation_status, generation_metadata
                         FROM "{schema}".messages
                        WHERE conversation_id = :cid
                        ORDER BY created_at ASC'''),
                {"cid": c_rollback},
            )).mappings().all()
            assert len(stored) == 2
            assert stored[0]["role"] == "user"
            assert stored[0]["generation_status"] is None
            assert stored[1]["role"] == "assistant"
            assert stored[1]["generation_status"] == "failed"
            assert stored[1]["generation_metadata"] == {"error_type": "WebSearchError"}

    finally:
        for task in list(competing_tasks):
            if not task.done():
                task.cancel()
        if competing_tasks:
            await asyncio.gather(*competing_tasks, return_exceptions=True)
        await engine.dispose()
        if schema_created:
            cleanup_engine = create_async_engine(database_url)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    assert await connection.scalar(text(
                        "SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname=:schema)"
                    ), {"schema": schema}) is False
            finally:
                await cleanup_engine.dispose()
