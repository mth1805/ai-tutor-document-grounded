-- C2.37: Atomically fence active generations and persist direct pre-snapshot replies.
-- Locks public.conversations FOR UPDATE in the exact same lock order as
-- create_chat_generation_with_snapshot so direct replies and snapshot acceptance
-- serialize cleanly without TOCTOU races or deadlocks.

CREATE OR REPLACE FUNCTION public.create_direct_chat_reply_messages(
    p_conversation_id UUID,
    p_user_id UUID,
    p_user_content TEXT,
    p_assistant_content TEXT,
    p_assistant_citations JSONB DEFAULT '[]'::jsonb,
    p_assistant_generation_status TEXT DEFAULT 'completed',
    p_assistant_generation_metadata JSONB DEFAULT NULL
) RETURNS TABLE(user_message_id UUID, assistant_message_id UUID)
LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp AS $$
DECLARE
    v_user_message_id UUID;
    v_assistant_message_id UUID;
    v_user_created_at TIMESTAMPTZ;
    v_assistant_created_at TIMESTAMPTZ;
BEGIN
    IF p_conversation_id IS NULL OR p_user_id IS NULL THEN
        RAISE EXCEPTION 'conversation not found or unauthorized' USING ERRCODE = '42501';
    END IF;
    IF p_user_content IS NULL OR length(btrim(p_user_content)) = 0
       OR p_assistant_content IS NULL OR length(btrim(p_assistant_content)) = 0 THEN
        RAISE EXCEPTION 'direct reply content must not be empty' USING ERRCODE = '22023';
    END IF;
    IF p_assistant_generation_status IS NULL
       OR p_assistant_generation_status NOT IN (
           'completed', 'incomplete', 'interrupted', 'blocked', 'failed', 'unverified'
       ) THEN
        RAISE EXCEPTION 'invalid assistant generation_status' USING ERRCODE = '22023';
    END IF;
    IF p_assistant_citations IS NOT NULL
       AND jsonb_typeof(p_assistant_citations) IS DISTINCT FROM 'array' THEN
        RAISE EXCEPTION 'invalid assistant citations' USING ERRCODE = '22023';
    END IF;
    IF p_assistant_generation_metadata IS NOT NULL
       AND jsonb_typeof(p_assistant_generation_metadata) IS DISTINCT FROM 'object' THEN
        RAISE EXCEPTION 'invalid assistant generation_metadata' USING ERRCODE = '22023';
    END IF;

    -- Acquire the conversation row lock first (consistent with create_chat_generation_with_snapshot).
    PERFORM 1
      FROM public.conversations c
     WHERE c.id = p_conversation_id
       AND c.user_id = p_user_id
     FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'conversation not found or unauthorized' USING ERRCODE = '42501';
    END IF;

    -- Fence against any active generation while holding the conversation row lock.
    IF EXISTS (
        SELECT 1
          FROM public.chat_generation_runs r
         WHERE r.conversation_id = p_conversation_id
           AND r.state IN ('queued', 'dispatching', 'running', 'cancel_requested')
    ) THEN
        RAISE EXCEPTION 'ACTIVE_GENERATION_EXISTS'
            USING ERRCODE = 'PZ001',
                  DETAIL = 'conversation already has an active generation';
    END IF;

    v_user_message_id := gen_random_uuid();
    v_assistant_message_id := gen_random_uuid();
    v_user_created_at := clock_timestamp();
    v_assistant_created_at := v_user_created_at + interval '1 microsecond';

    INSERT INTO public.messages (
        id, conversation_id, role, content, citations,
        generation_status, generation_metadata, created_at
    ) VALUES (
        v_user_message_id, p_conversation_id, 'user', btrim(p_user_content),
        '[]'::jsonb, NULL, NULL, v_user_created_at
    );

    INSERT INTO public.messages (
        id, conversation_id, role, content, citations,
        generation_status, generation_metadata, created_at
    ) VALUES (
        v_assistant_message_id, p_conversation_id, 'assistant', btrim(p_assistant_content),
        COALESCE(p_assistant_citations, '[]'::jsonb), p_assistant_generation_status,
        p_assistant_generation_metadata, v_assistant_created_at
    );

    RETURN QUERY SELECT v_user_message_id, v_assistant_message_id;
END;
$$;

REVOKE ALL ON FUNCTION public.create_direct_chat_reply_messages(
    UUID, UUID, TEXT, TEXT, JSONB, TEXT, JSONB
) FROM PUBLIC, anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.create_direct_chat_reply_messages(
    UUID, UUID, TEXT, TEXT, JSONB, TEXT, JSONB
) TO service_role;
