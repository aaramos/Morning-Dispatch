from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from backend.agents.critic import (
    AUTO_REPAIR_ACTIONS,
    CRITIC_FINDING_TYPES,
    CRITIC_SEVERITIES,
    MAX_CRITIC_ARTICLES,
    MAX_CRITIC_REASON_CHARS,
    MAX_CRITIC_SUMMARY_CHARS,
    MAX_REQUIRED_CRITIC_MAX_TOKENS,
    MIN_REQUIRED_CRITIC_MAX_TOKENS,
    REQUIRED_CRITIC_BASE_TOKENS,
    REQUIRED_CRITIC_TOKENS_PER_FINDING,
    _required_critic_max_tokens,
    _valid_critic_payload,
    apply_critic_repairs,
)
from backend.agents.digestor.base import NormalizedPayload
from backend.agents.inference_contract import RequiredInferenceError
from backend.agents.librarian.articles import ArticleFetchResult


def _article(index: int) -> ArticleFetchResult:
    url = f"https://example.com/story-{index}"
    payload = NormalizedPayload(
        id=f"story-{index}",
        source_type="foreign_web",
        source_name="Example",
        original_url=url,
        raw_text=f"Detailed agent reliability evidence for story {index}.",
        metadata={"title": f"Story {index}"},
    )
    return ArticleFetchResult(
        payload=payload,
        original_url=url,
        final_url=url,
        canonical_url=url,
        title=f"Story {index}",
        text=payload.raw_text,
        excerpt=payload.raw_text,
        domain="example.com",
        status="fetched",
        tier="main",
        link_score=0.9,
        relevance_score=0.8,
    )


def _valid_payload() -> dict[str, Any]:
    return {
        "publishable": True,
        "summary": "The issue is ready to publish.",
        "findings": [],
    }


@pytest.mark.anyio
async def test_required_critic_sends_same_strict_schema_on_initial_and_repair(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "backend.agents.critic.record_model_response_metric",
        lambda **_kwargs: None,
    )

    class RepairingModel:
        config = SimpleNamespace(model="critic-schema-test")

        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        async def complete_json_with_metrics(self, **kwargs):
            self.requests.append(kwargs)
            if len(self.requests) == 1:
                return SimpleNamespace(), {
                    **_valid_payload(),
                    "unexpected": "reject",
                }
            return SimpleNamespace(), _valid_payload()

    model = RepairingModel()
    updated, decisions = await apply_critic_repairs(
        {"name": "Agent Reliability", "interest": "Agent reliability"},
        [],
        [_article(0), _article(1)],
        model_client=model,
        required_inference=True,
    )

    assert len(updated) == 2
    assert decisions[-1].decision == "publishable"
    assert len(model.requests) == 2
    assert "previous response failed" in model.requests[1]["prompt"]
    assert all(
        request["max_tokens"] == _required_critic_max_tokens(2)
        for request in model.requests
    )
    assert model.requests[0]["response_schema"] == model.requests[1]["response_schema"]
    schema = model.requests[0]["response_schema"]
    assert schema["required"] == ["publishable", "summary", "findings"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["summary"] == {
        "type": "string",
        "minLength": 1,
        "maxLength": MAX_CRITIC_SUMMARY_CHARS,
    }
    findings = schema["properties"]["findings"]
    assert findings["minItems"] == 0
    assert findings["maxItems"] == 2
    finding = findings["items"]
    assert finding["required"] == [
        "type",
        "target_index",
        "severity",
        "recommended_action",
        "reason",
    ]
    assert finding["additionalProperties"] is False
    assert finding["properties"]["type"]["enum"] == sorted(
        CRITIC_FINDING_TYPES
    )
    assert finding["properties"]["severity"]["enum"] == sorted(
        CRITIC_SEVERITIES
    )
    assert finding["properties"]["recommended_action"]["enum"] == sorted(
        AUTO_REPAIR_ACTIONS | {"none"}
    )
    assert finding["properties"]["target_index"] == {
        "anyOf": [
            {"type": "integer", "enum": [0, 1]},
            {"type": "null"},
        ]
    }
    assert finding["properties"]["reason"] == {
        "type": "string",
        "minLength": 1,
        "maxLength": MAX_CRITIC_REASON_CHARS,
    }


@pytest.mark.anyio
async def test_optional_critic_does_not_send_provider_response_schema() -> None:
    class OptionalModel:
        config = SimpleNamespace(model="optional-critic")

        def __init__(self) -> None:
            self.request: dict[str, Any] | None = None

        async def complete_json(self, **kwargs):
            self.request = kwargs
            return _valid_payload()

    model = OptionalModel()
    await apply_critic_repairs(
        {"name": "Agent Reliability", "interest": "Agent reliability"},
        [],
        [_article(0), _article(1)],
        model_client=model,
        required_inference=False,
    )

    assert model.request is not None
    assert "response_schema" not in model.request
    assert model.request["max_tokens"] == 1400


@pytest.mark.parametrize(
    "payload",
    [
        {
            **_valid_payload(),
            "unexpected": "not allowed",
        },
        {
            "publishable": False,
            "summary": "Invalid target.",
            "findings": [
                {
                    "type": "weak_lead",
                    "target_index": 7,
                    "severity": "high",
                    "recommended_action": "replace_lead",
                    "reason": "Index was not supplied.",
                }
            ],
        },
        {
            "publishable": False,
            "summary": "Extra finding field.",
            "findings": [
                {
                    "type": "weak_lead",
                    "target_index": 1,
                    "severity": "high",
                    "recommended_action": "replace_lead",
                    "reason": "This lead is weak.",
                    "confidence": 0.9,
                }
            ],
        },
    ],
)
def test_required_critic_validator_rejects_extra_fields_and_unknown_indexes(
    payload,
) -> None:
    assert _valid_critic_payload(payload, [0, 1]) is False
    assert _valid_critic_payload(_valid_payload(), [0, 1]) is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("type", "unsupported"),
        ("target_index", True),
        ("severity", "critical"),
        ("recommended_action", "rewrite_everything"),
        ("reason", "x" * (MAX_CRITIC_REASON_CHARS + 1)),
    ],
)
def test_required_critic_validator_enforces_finding_types_and_bounds(
    field,
    value,
) -> None:
    finding = {
        "type": "thin_context",
        "target_index": 1,
        "severity": "medium",
        "recommended_action": "demote_article",
        "reason": "The story needs more context.",
    }
    finding[field] = value
    payload = {
        "publishable": False,
        "summary": "One finding needs attention.",
        "findings": [finding],
    }

    assert _valid_critic_payload(payload, [0, 1]) is False


def test_required_critic_validator_bounds_summary_and_finding_count() -> None:
    oversized_summary = {
        **_valid_payload(),
        "summary": "x" * (MAX_CRITIC_SUMMARY_CHARS + 1),
    }
    finding = {
        "type": "thin_context",
        "target_index": None,
        "severity": "medium",
        "recommended_action": "none",
        "reason": "The issue needs more context.",
    }
    too_many_findings = {
        "publishable": False,
        "summary": "Too many findings.",
        "findings": [finding, finding, finding],
    }

    assert _valid_critic_payload(oversized_summary, [0, 1]) is False
    assert _valid_critic_payload(too_many_findings, [0, 1]) is False


def test_required_critic_output_budget_scales_from_active_article_count() -> None:
    assert _required_critic_max_tokens(1) == MIN_REQUIRED_CRITIC_MAX_TOKENS
    multi_article_count = 12
    assert _required_critic_max_tokens(multi_article_count) == (
        REQUIRED_CRITIC_BASE_TOKENS
        + multi_article_count * REQUIRED_CRITIC_TOKENS_PER_FINDING
    )
    assert (
        _required_critic_max_tokens(MAX_CRITIC_ARTICLES)
        == MAX_REQUIRED_CRITIC_MAX_TOKENS
    )


@pytest.mark.anyio
async def test_required_critic_repairs_once_then_fails_invalid_index() -> None:
    class InvalidIndexModel:
        config = SimpleNamespace(model="invalid-index-critic")

        def __init__(self) -> None:
            self.calls = 0

        async def complete_json(self, **_kwargs):
            self.calls += 1
            return {
                "publishable": False,
                "summary": "Invalid target.",
                "findings": [
                    {
                        "type": "weak_lead",
                        "target_index": 8,
                        "severity": "high",
                        "recommended_action": "replace_lead",
                        "reason": "The target index was not supplied.",
                    }
                ],
            }

    model = InvalidIndexModel()
    with pytest.raises(RequiredInferenceError) as raised:
        await apply_critic_repairs(
            {"name": "Agent Reliability", "interest": "Agent reliability"},
            [],
            [_article(0), _article(1)],
            model_client=model,
            required_inference=True,
        )

    assert raised.value.stage == "critic"
    assert raised.value.code == "invalid_response"
    assert raised.value.attempts == 2
    assert model.calls == 2


@pytest.mark.anyio
async def test_required_critic_caps_schema_and_prompt_to_active_article_limit() -> None:
    class CapturingModel:
        config = SimpleNamespace(model="capped-critic")

        def __init__(self) -> None:
            self.request: dict[str, Any] | None = None

        async def complete_json(self, **kwargs):
            self.request = kwargs
            return _valid_payload()

    model = CapturingModel()
    await apply_critic_repairs(
        {"name": "Agent Reliability", "interest": "Agent reliability"},
        [],
        [_article(index) for index in range(MAX_CRITIC_ARTICLES + 25)],
        model_client=model,
        required_inference=True,
    )

    assert model.request is not None
    assert (
        model.request["max_tokens"]
        == MAX_REQUIRED_CRITIC_MAX_TOKENS
    )
    schema = model.request["response_schema"]
    findings = schema["properties"]["findings"]
    assert findings["maxItems"] == MAX_CRITIC_ARTICLES
    assert findings["items"]["properties"]["target_index"]["anyOf"][0][
        "enum"
    ] == list(range(MAX_CRITIC_ARTICLES))
    assert len(json.loads(model.request["prompt"])["articles"]) == (
        MAX_CRITIC_ARTICLES
    )
