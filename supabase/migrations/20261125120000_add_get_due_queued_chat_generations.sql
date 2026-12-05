-- C2.5: Add a service-role-only RPC that returns due queued generations for
-- dispatch polling. The dispatcher claims each generation individually via
-- claim_chat_generation_dispatch, so this function only reads state.
--
-- Only generations whose state = 'queued' and next_dispatch_at <= now() are returned.
-- Only the generation_id is returned; dispatch tokens are issued by
-- claim_chat_generation_dispatch, never read here.

CREATE OR REPLACE FUNCTION public.get_due_queued_chat_generations(
    p_limit INTEGER DEFAULT 20
) RETURNS TABLE(generation_id UUID)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $$
    SELECT generation_id
      FROM public.chat_generation_runs
     WHERE state = 'queued'
       AND next_dispatch_at <= now()
     ORDER BY next_dispatch_at ASC
     LIMIT GREATEST(1, LEAST(COALESCE(p_limit, 20), 100));
$$;

REVOKE ALL ON FUNCTION public.get_due_queued_chat_generations(INTEGER)
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.get_due_queued_chat_generations(INTEGER) TO service_role;

ALTER FUNCTION public.get_due_queued_chat_generations(INTEGER)
    OWNER TO postgres;
