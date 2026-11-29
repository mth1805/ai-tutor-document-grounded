-- C2.3 prerequisite: accept only snapshots that freeze every supported
-- generation setting needed by an independently executing worker.

-- Keep existing v1 rows inspectable while allowing new v2 snapshot rows.
ALTER TABLE public.chat_generation_context_snapshots
    DROP CONSTRAINT chat_generation_context_snapshots_snapshot_version_check;
ALTER TABLE public.chat_generation_context_snapshots
    ADD CONSTRAINT chat_generation_context_snapshots_snapshot_version_check
    CHECK (snapshot_version IN (1, 2));

CREATE FUNCTION public._validate_generation_configuration_snapshot_v2(p_snapshot JSONB)
RETURNS BOOLEAN
LANGUAGE plpgsql IMMUTABLE SECURITY INVOKER
SET search_path = pg_catalog, public, pg_temp AS $$
DECLARE
    v_call JSONB;
    v_config JSONB;
    v_parameters JSONB;
    v_provider TEXT;
    v_model TEXT;
    v_thinking TEXT;
    v_output_tokens NUMERIC;
    v_summary_model JSONB;
    v_expected_output_tokens NUMERIC;
BEGIN
    IF jsonb_typeof(p_snapshot) IS DISTINCT FROM 'object'
       OR jsonb_typeof(p_snapshot->'snapshot_schema_version') IS DISTINCT FROM 'number'
       OR p_snapshot->>'snapshot_schema_version' IS DISTINCT FROM '2'
       OR jsonb_typeof(p_snapshot->'prompt_plan') IS DISTINCT FROM 'array'
       OR jsonb_array_length(p_snapshot->'prompt_plan') < 1 THEN
        RETURN false;
    END IF;

    FOR v_call IN SELECT value FROM jsonb_array_elements(p_snapshot->'prompt_plan')
    LOOP
        v_config := v_call->'generation_config';
        IF jsonb_typeof(v_config) IS DISTINCT FROM 'object'
           OR (v_config - ARRAY[
                'generation_config_version', 'provider', 'model', 'thinking_level',
                'generation_parameters'
           ]) <> '{}'::jsonb
           OR NOT (v_config ?& ARRAY[
                'generation_config_version', 'provider', 'model', 'thinking_level',
                'generation_parameters'
           ])
           OR jsonb_typeof(v_config->'generation_config_version') IS DISTINCT FROM 'number'
           OR jsonb_typeof(v_config->'provider') IS DISTINCT FROM 'string'
           OR jsonb_typeof(v_config->'model') IS DISTINCT FROM 'string'
           OR jsonb_typeof(v_config->'thinking_level') NOT IN ('string', 'null')
           OR v_config->>'generation_config_version' IS DISTINCT FROM '1'
           OR jsonb_typeof(v_config->'generation_parameters') IS DISTINCT FROM 'object' THEN
            RETURN false;
        END IF;

        v_provider := v_config->>'provider';
        v_model := v_config->>'model';
        v_thinking := v_config->>'thinking_level';
        v_parameters := v_config->'generation_parameters';
        IF (v_parameters - ARRAY['max_output_tokens']) <> '{}'::jsonb
           OR NOT (v_parameters ? 'max_output_tokens')
           OR jsonb_typeof(v_parameters->'max_output_tokens') IS DISTINCT FROM 'number'
           OR v_model IS NULL OR length(btrim(v_model)) NOT BETWEEN 1 AND 128 THEN
            RETURN false;
        END IF;

        BEGIN
            v_output_tokens := (v_parameters->>'max_output_tokens')::numeric;
        EXCEPTION WHEN OTHERS THEN
            RETURN false;
        END;
        IF v_output_tokens < 1 OR v_output_tokens > 8192
           OR trunc(v_output_tokens) <> v_output_tokens THEN
            RETURN false;
        END IF;

        IF v_provider = 'gemini' THEN
            IF v_model = 'mock' OR v_thinking IS NULL
               OR v_thinking NOT IN ('minimal', 'low', 'medium', 'high') THEN
                RETURN false;
            END IF;
        ELSIF v_provider = 'mock' THEN
            IF v_model <> 'mock' OR v_thinking IS NOT NULL THEN
                RETURN false;
            END IF;
        ELSE
            RETURN false;
        END IF;

        IF p_snapshot->>'generation_path' = 'whole_document_summary' THEN
            v_summary_model := p_snapshot #> '{whole_document_summary_plan,model_configuration}';
            IF jsonb_typeof(v_summary_model) IS DISTINCT FROM 'object'
               OR jsonb_typeof(v_summary_model->'provider') IS DISTINCT FROM 'string'
               OR jsonb_typeof(v_summary_model->'model_name') IS DISTINCT FROM 'string'
               OR jsonb_typeof(v_summary_model->'generation_config_version') IS DISTINCT FROM 'string'
               OR jsonb_typeof(v_summary_model->'thinking_level') NOT IN ('string', 'null')
               OR v_summary_model->>'generation_config_version' IS DISTINCT FROM 'gemini-summary-config-v1'
               OR v_summary_model->>'provider' IS DISTINCT FROM v_provider
               OR v_summary_model->>'model_name' IS DISTINCT FROM v_model
               OR v_summary_model->>'thinking_level' IS DISTINCT FROM v_thinking THEN
                RETURN false;
            END IF;

            IF v_call->>'stage' = 'direct' THEN
                v_expected_output_tokens :=
                    (p_snapshot #>> '{whole_document_summary_plan,final_output_tokens}')::numeric;
            ELSIF v_call->>'stage' LIKE 'map\_%' ESCAPE '\' THEN
                v_expected_output_tokens :=
                    (p_snapshot #>> '{whole_document_summary_plan,map_output_tokens}')::numeric;
            ELSE
                RETURN false;
            END IF;
            IF v_output_tokens IS DISTINCT FROM v_expected_output_tokens THEN
                RETURN false;
            END IF;
        END IF;
    END LOOP;
    RETURN true;
END;
$$;

REVOKE ALL ON FUNCTION public._validate_generation_configuration_snapshot_v2(JSONB)
    FROM PUBLIC, anon, authenticated, service_role;

-- Preserve the existing private function owner, SECURITY DEFINER behavior,
-- search_path, RPC signature, wrapper, and ACLs while updating its version gate.
DO $$
DECLARE
    v_definition TEXT;
    v_old_version TEXT := 'p_snapshot_version IS DISTINCT FROM 1';
    v_new_version TEXT := 'p_snapshot_version IS DISTINCT FROM 2';
    v_old_guard TEXT :=
        'OR p_snapshot->>''generation_path'' NOT IN (''document'', ''web_fallback'', ''whole_document_summary'') THEN';
    v_new_guard TEXT :=
        'OR p_snapshot->>''generation_path'' NOT IN (''document'', ''web_fallback'', ''whole_document_summary'')' ||
        ' OR NOT public._validate_generation_configuration_snapshot_v2(p_snapshot) THEN';
BEGIN
    SELECT pg_get_functiondef(
        'public.create_chat_generation_with_snapshot_service_internal(uuid,uuid,uuid,bigint,text,text,text,uuid,uuid,uuid,smallint,jsonb,text,text,text)'::regprocedure
    ) INTO STRICT v_definition;

    IF position(v_old_version IN v_definition) = 0
       OR position(v_old_guard IN v_definition) = 0 THEN
        RAISE EXCEPTION 'unexpected snapshot acceptance function definition';
    END IF;

    v_definition := replace(v_definition, v_old_version, v_new_version);
    v_definition := replace(v_definition, v_old_guard, v_new_guard);
    EXECUTE v_definition;
END;
$$;
