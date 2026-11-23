-- C2.1: acceptance is a trusted backend operation; workers need a fenced
-- heartbeat that also reports cancellation without exposing checkpoint data.

ALTER FUNCTION public.create_chat_generation_with_snapshot(
    UUID, UUID, UUID, BIGINT, TEXT, TEXT, TEXT, UUID, UUID, UUID, SMALLINT,
    JSONB, TEXT, TEXT, TEXT
) RENAME TO create_chat_generation_with_snapshot_service_internal;

REVOKE ALL ON FUNCTION public.create_chat_generation_with_snapshot_service_internal(
    UUID, UUID, UUID, BIGINT, TEXT, TEXT, TEXT, UUID, UUID, UUID, SMALLINT,
    JSONB, TEXT, TEXT, TEXT
) FROM PUBLIC, anon, authenticated, service_role;

CREATE FUNCTION public.create_chat_generation_with_snapshot(
    p_generation_id UUID,
    p_conversation_id UUID,
    p_user_id UUID,
    p_expected_conversation_version BIGINT,
    p_request_fingerprint TEXT,
    p_content TEXT,
    p_chat_mode TEXT,
    p_workspace_id UUID,
    p_document_id UUID,
    p_active_document_id UUID,
    p_snapshot_version SMALLINT,
    p_snapshot JSONB,
    p_context_hash TEXT,
    p_canonical_snapshot TEXT,
    p_canonical_request TEXT
) RETURNS TABLE(generation_id UUID, state TEXT, user_message_id UUID, reused BOOLEAN)
LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, public, auth, pg_temp AS $$
BEGIN
    IF p_user_id IS NULL THEN
        RAISE EXCEPTION 'conversation not found or unauthorized' USING ERRCODE = '42501';
    END IF;

    -- The service-role-only grant protects this trusted binding. The renamed
    -- original RPC still performs all conversation/workspace/document/evidence,
    -- fingerprint, hash, version, and atomic-write checks.
    PERFORM set_config('request.jwt.claim.sub', p_user_id::text, true);
    RETURN QUERY
    SELECT * FROM public.create_chat_generation_with_snapshot_service_internal(
        p_generation_id, p_conversation_id, p_user_id,
        p_expected_conversation_version, p_request_fingerprint, p_content,
        p_chat_mode, p_workspace_id, p_document_id, p_active_document_id,
        p_snapshot_version, p_snapshot, p_context_hash, p_canonical_snapshot,
        p_canonical_request
    );
END;
$$;

-- The SECURITY DEFINER wrapper must run as the private function's owner so its
-- nested call remains executable even when migrations are run by a different
-- privileged role. Keep the private function's grants revoked from all callers.
DO $$
DECLARE
    v_internal_owner NAME;
BEGIN
    SELECT pg_get_userbyid(p.proowner)::name
      INTO STRICT v_internal_owner
      FROM pg_proc AS p
     WHERE p.oid = 'public.create_chat_generation_with_snapshot_service_internal(
         uuid, uuid, uuid, bigint, text, text, text, uuid, uuid, uuid, smallint,
         jsonb, text, text, text
     )'::regprocedure;

    EXECUTE format(
        'ALTER FUNCTION public.create_chat_generation_with_snapshot(
             uuid, uuid, uuid, bigint, text, text, text, uuid, uuid, uuid, smallint,
             jsonb, text, text, text
         ) OWNER TO %I',
        v_internal_owner
    );
END;
$$;

REVOKE ALL ON FUNCTION public.create_chat_generation_with_snapshot(
    UUID, UUID, UUID, BIGINT, TEXT, TEXT, TEXT, UUID, UUID, UUID, SMALLINT,
    JSONB, TEXT, TEXT, TEXT
) FROM PUBLIC, anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.create_chat_generation_with_snapshot(
    UUID, UUID, UUID, BIGINT, TEXT, TEXT, TEXT, UUID, UUID, UUID, SMALLINT,
    JSONB, TEXT, TEXT, TEXT
) TO service_role;

CREATE OR REPLACE FUNCTION public.heartbeat_chat_generation_worker_status(
    p_generation_id UUID,
    p_worker_token UUID,
    p_worker_epoch BIGINT,
    p_lease_seconds INTEGER DEFAULT 20
) RETURNS TABLE(state TEXT, cancellation_reason TEXT)
LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp AS $$
DECLARE
    r public.chat_generation_runs%ROWTYPE;
    v_now TIMESTAMPTZ;
    v_state TEXT;
    v_cancel_reason TEXT;
BEGIN
    IF p_generation_id IS NULL OR p_worker_token IS NULL OR p_worker_epoch IS NULL THEN
        RETURN;
    END IF;

    SELECT * INTO r FROM public.chat_generation_runs
     WHERE generation_id = p_generation_id FOR UPDATE;
    IF NOT FOUND THEN RETURN; END IF;
    v_now := clock_timestamp();

    IF r.worker_token IS DISTINCT FROM p_worker_token
       OR r.worker_epoch IS DISTINCT FROM p_worker_epoch
       OR r.state NOT IN ('running', 'cancel_requested')
       OR r.worker_lease_expires_at IS NULL
       OR r.worker_lease_expires_at <= v_now THEN
        RETURN;
    END IF;

    UPDATE public.chat_generation_runs AS run
       SET worker_heartbeat_at = v_now,
           worker_lease_expires_at = v_now + make_interval(
               secs => GREATEST(10, LEAST(p_lease_seconds, 120))
           )
     WHERE run.generation_id = p_generation_id
       AND run.worker_token = p_worker_token
       AND run.worker_epoch = p_worker_epoch
       AND run.state IN ('running', 'cancel_requested')
       AND run.worker_lease_expires_at > v_now
     RETURNING run.state::text, run.cancel_reason
          INTO v_state, v_cancel_reason;
    IF NOT FOUND THEN RETURN; END IF;

    RETURN QUERY SELECT v_state, v_cancel_reason;
END;
$$;

REVOKE ALL ON FUNCTION public.heartbeat_chat_generation_worker_status(UUID, UUID, BIGINT, INTEGER)
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.heartbeat_chat_generation_worker_status(UUID, UUID, BIGINT, INTEGER)
    TO service_role;
