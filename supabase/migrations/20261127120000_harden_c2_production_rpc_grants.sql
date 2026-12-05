-- C2 Production Hardening: grant EXECUTE on user-scoped generation lifecycle
-- RPCs to service_role so backend API endpoints and SSE bridges running under
-- service_role_session(verified_user=...) can invoke them without 42501 errors.
--
-- Security invariant:
-- All three functions remain SECURITY DEFINER and continue to enforce
-- `WHERE generation_id = p_generation_id AND user_id = auth.uid()`, so
-- service_role callers must bind a verified user subject via
-- `request.jwt.claim.sub` / `request.jwt.claims` (enforced by
-- `service_role_session(verified_user=...)`). PUBLIC and anon remain revoked.

REVOKE ALL ON FUNCTION public.request_chat_generation_cancel(UUID) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.upsert_chat_generation_subscriber(UUID, UUID, INTEGER) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.release_chat_generation_subscriber(UUID, UUID) FROM PUBLIC, anon;

GRANT EXECUTE ON FUNCTION public.request_chat_generation_cancel(UUID) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.upsert_chat_generation_subscriber(UUID, UUID, INTEGER) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.release_chat_generation_subscriber(UUID, UUID) TO authenticated, service_role;
