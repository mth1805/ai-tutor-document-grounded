-- C2 Production Fix: run deferred chat generation integrity trigger function as
-- SECURITY DEFINER so COMMIT-time checks under service_role succeed without
-- granting service_role SELECT/INSERT privileges on public.messages.
--
-- Security invariants:
-- 1. public.assert_chat_generation_integrity() is a read-only RETURNS TRIGGER
--    function that returns NULL or raises a static 23514 constraint error.
-- 2. All referenced tables (public.chat_generation_runs, public.messages) are
--    explicitly schema-qualified, allowing minimal search_path = pg_catalog, pg_temp.
-- 3. Direct EXECUTE is revoked from PUBLIC, anon, authenticated, and service_role;
--    PostgreSQL invokes trigger functions internally without checking caller EXECUTE.
-- 4. service_role retains ZERO privileges on public.messages.

ALTER FUNCTION public.assert_chat_generation_integrity()
    SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp;

REVOKE ALL ON FUNCTION public.assert_chat_generation_integrity()
    FROM PUBLIC, anon, authenticated, service_role;

DO $$
DECLARE
    v_fn_owner OID;
    v_runs_owner OID;
    v_messages_owner OID;
BEGIN
    SELECT p.proowner INTO STRICT v_fn_owner
      FROM pg_catalog.pg_proc p
     WHERE p.oid = 'public.assert_chat_generation_integrity()'::regprocedure;

    SELECT c.relowner INTO STRICT v_runs_owner
      FROM pg_catalog.pg_class c
     WHERE c.oid = 'public.chat_generation_runs'::regclass;

    SELECT c.relowner INTO STRICT v_messages_owner
      FROM pg_catalog.pg_class c
     WHERE c.oid = 'public.messages'::regclass;

    IF v_fn_owner IS DISTINCT FROM v_runs_owner
       OR v_fn_owner IS DISTINCT FROM v_messages_owner THEN
        RAISE EXCEPTION 'assert_chat_generation_integrity owner must match chat_generation_runs and messages owner';
    END IF;

    IF NOT pg_catalog.has_table_privilege(v_fn_owner, 'public.chat_generation_runs', 'SELECT')
       OR NOT pg_catalog.has_table_privilege(v_fn_owner, 'public.messages', 'SELECT') THEN
        RAISE EXCEPTION 'assert_chat_generation_integrity owner lacks required SELECT privileges';
    END IF;
END;
$$;
