"""Tests for immutable, versioned provider settings in accepted snapshots."""
import copy
import hashlib
import uuid

import pytest

from app.llm.generation_config import GenerationConfiguration
from app.llm.factory import get_llm_provider_for_generation
from app.llm.gemini_provider import GeminiProvider
from app.services import chat_generation_context as context


def _payload():
    source_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    return {
        "original_request": "Explain cell respiration",
        "normalized_mode": "Detailed Guidance",
        "workspace_id": str(uuid.uuid4()),
        "selected_document_ids": [str(uuid.uuid4())],
        "history": [{"role": "user", "content": "What is ATP?"}],
        "resolved_document_references": {"document_id": source_id, "resolution": "explicit"},
        "generation_path": "document",
        "system_instruction": "Captured system instruction",
        "prompt_plan": [
            {"stage": "map_1", "prompt": "first call", "max_output_tokens": 512},
            {"stage": "final", "prompt": "second call", "max_output_tokens": 2048},
        ],
        "evidence": [{
            "source_index": 1, "document_id": source_id, "document_name": "Biology.pdf",
            "chunk_id": chunk_id, "page_start": 2, "page_end": 3,
            "content": "Captured evidence",
        }],
        "routing_decisions": {"route": "QUALITY", "evidence_sufficient": True},
        "citation_sources": [{
            "source_index": 1, "document_id": source_id, "document_name": "Biology.pdf",
            "chunk_id": chunk_id, "page_start": 2, "page_end": 3,
        }],
        "web_results": [], "solver_output": None,
        "whole_document_source_chunks": [], "whole_document_summary_plan": None,
    }


def _provider(model="model-a", thinking="low"):
    return GeminiProvider(
        api_key="never-serialized-test-key", model_name=model, thinking_level=thinking,
    )


def test_acceptance_captures_trusted_effective_config_per_call():
    prepared = context.prepare_snapshot(_payload(), provider=_provider())

    assert prepared.version == 2
    assert prepared.payload["snapshot_schema_version"] == 2
    configs = [call["generation_config"] for call in prepared.payload["prompt_plan"]]
    assert [config["generation_config_version"] for config in configs] == [1, 1]
    assert [config["provider"] for config in configs] == ["gemini", "gemini"]
    assert [config["model"] for config in configs] == ["model-a", "model-a"]
    assert [config["thinking_level"] for config in configs] == ["low", "low"]
    assert [config["generation_parameters"]["max_output_tokens"] for config in configs] == [512, 2048]
    assert "never-serialized-test-key" not in repr(prepared.payload)


def test_request_payload_cannot_inject_generation_configuration():
    payload = _payload()
    payload["generation_config"] = {"provider": "mock"}

    with pytest.raises(context.SnapshotPreparationError, match="incomplete"):
        context.prepare_snapshot(payload, provider=_provider())


@pytest.mark.parametrize("override", [
    {"snapshot_schema_version": 99},
    {"generation_config_version": 2},
    {"provider": "other"},
    {"model": ""},
    {"model": "   "},
    {"thinking_level": "invalid"},
    {"generation_parameters": {"max_output_tokens": 0}},
    {"generation_parameters": {"max_output_tokens": 8193}},
])
def test_unknown_or_invalid_snapshot_configuration_fails_closed(override):
    prepared = context.prepare_snapshot(_payload(), provider=_provider())
    changed = copy.deepcopy(prepared.payload)
    if "snapshot_schema_version" in override:
        changed.update(override)
    else:
        changed["prompt_plan"][0]["generation_config"].update(override)
    digest = hashlib.sha256(context.canonical_json_bytes(changed)).hexdigest()

    with pytest.raises(context.SnapshotPreparationError):
        context.verify_snapshot_for_execution(changed, digest, 2)


def test_current_snapshot_missing_generation_configuration_fails_closed():
    prepared = context.prepare_snapshot(_payload(), provider=_provider())
    changed = copy.deepcopy(prepared.payload)
    changed["prompt_plan"][0].pop("generation_config")
    digest = hashlib.sha256(context.canonical_json_bytes(changed)).hexdigest()

    with pytest.raises(context.SnapshotPreparationError):
        context.verify_snapshot_for_execution(changed, digest, 2)


def test_each_generation_config_field_is_covered_by_context_hash():
    prepared = context.prepare_snapshot(_payload(), provider=_provider())
    for key, value in (
        ("generation_config_version", 2),
        ("provider", "mock"),
        ("model", "model-b"),
        ("thinking_level", "high"),
    ):
        changed = copy.deepcopy(prepared.payload)
        changed["prompt_plan"][0]["generation_config"][key] = value
        assert hashlib.sha256(context.canonical_json_bytes(changed)).hexdigest() != prepared.context_hash

    changed = copy.deepcopy(prepared.payload)
    changed["prompt_plan"][0]["generation_config"]["generation_parameters"]["max_output_tokens"] += 1
    assert hashlib.sha256(context.canonical_json_bytes(changed)).hexdigest() != prepared.context_hash


def test_canonical_hash_is_deterministic_for_equivalent_configuration_order():
    prepared = context.prepare_snapshot(_payload(), provider=_provider())
    reordered = copy.deepcopy(prepared.payload)
    config = reordered["prompt_plan"][0]["generation_config"]
    reordered["prompt_plan"][0]["generation_config"] = dict(reversed(list(config.items())))

    assert context.canonical_json_bytes(reordered) == context.canonical_json_bytes(prepared.payload)
    context.verify_snapshot_for_execution(reordered, prepared.context_hash, 2)


def test_historical_snapshot_remains_inspectable_but_not_executable():
    # Historical hashes were calculated from the normalized schema-v1 model
    # dump, which includes its defaults and omits the newer schema marker.
    legacy = context.GenerationContextSnapshotV1.model_validate(_payload()).model_dump(mode="json")
    canonical = context.canonical_json_bytes(legacy)
    digest = hashlib.sha256(canonical).hexdigest()

    context.verify_snapshot(legacy, digest, snapshot_version=1)
    with pytest.raises(context.SnapshotPreparationError, match="Historical"):
        context.verify_snapshot_for_execution(legacy, digest, 1)


def test_runtime_model_drift_does_not_override_snapshot_configuration(monkeypatch):
    import app.llm.factory as factory
    import app.llm.gemini_provider as gemini_module

    monkeypatch.setattr(factory.settings, "GEMINI_API_KEY", "runtime-secret")
    provider_a = _provider(model="model-a", thinking="low")
    prepared = context.prepare_snapshot(_payload(), provider=provider_a)

    # Environment changes after acceptance must not affect snapshot reads or
    # future provider construction.
    monkeypatch.setattr(factory.settings, "GEMINI_MODEL", "model-b")
    monkeypatch.setattr(factory.settings, "GEMINI_THINKING_LEVEL", "high")
    monkeypatch.setattr(factory.settings, "LLM_PROVIDER", "mock")
    monkeypatch.setattr(gemini_module.genai, "Client", lambda **kwargs: object())

    snapshot = context.verify_snapshot_for_execution(
        prepared.payload, prepared.context_hash, prepared.version,
    )
    providers = [
        get_llm_provider_for_generation(call.generation_config)
        for call in snapshot.prompt_plan
    ]

    assert [provider.model_name for provider in providers] == ["model-a", "model-a"]
    assert [provider.thinking_level for provider in providers] == ["low", "low"]
    assert [provider.max_output_tokens for provider in providers] == [512, 2048]
    assert all(provider.api_key == "runtime-secret" for provider in providers)


def test_snapshot_provider_factory_rejects_unvalidated_or_incomplete_configuration():
    with pytest.raises(Exception, match="validated immutable"):
        get_llm_provider_for_generation({"provider": "gemini"})

    with pytest.raises(ValueError):
        GenerationConfiguration(
            provider="gemini", model="model-a", thinking_level=None,
            generation_parameters={"max_output_tokens": 100},
        )
