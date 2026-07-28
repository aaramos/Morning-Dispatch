"""Fail-closed contract for required Agentic V2 model stages."""

from __future__ import annotations

import re
from typing import Any

from backend.agents.model import ModelClientError

_SAFE_TOKEN_RE = re.compile(r"[^a-z0-9_.-]+")
_ALLOWED_STAGES = {"librarian", "source_audit", "editorial", "critic"}
_ALLOWED_CODES = {
    "model_unavailable",
    "model_timeout",
    "invalid_response",
    "model_failure",
    "budget_exhausted",
}


def _safe_token(value: object, fallback: str) -> str:
    clean = _SAFE_TOKEN_RE.sub("_", str(value or "").strip().casefold()).strip("_")
    return clean[:64] or fallback


class RequiredInferenceError(RuntimeError):
    """Safe structured failure for a required model-backed semantic stage."""

    def __init__(
        self,
        *,
        stage: str,
        code: str,
        status: str,
        attempts: int = 1,
    ) -> None:
        safe_stage = _safe_token(stage, "unknown")
        safe_code = _safe_token(code, "model_failure")
        if safe_stage not in _ALLOWED_STAGES:
            safe_stage = "unknown"
        if safe_code not in _ALLOWED_CODES:
            safe_code = "model_failure"
        self.stage = safe_stage
        self.code = safe_code
        self.status = _safe_token(status, "model_error")
        self.attempts = max(1, min(int(attempts), 2))
        super().__init__(
            f"Required {self.stage} inference blocked ({self.code}:{self.status})"
        )

    def to_progress(self) -> dict[str, Any]:
        return {
            "status": "blocked",
            "stage": self.stage,
            "code": self.code,
            "model_status": self.status,
            "attempts": self.attempts,
            "safe_to_retry": True,
            "semantic_fallback_used": False,
        }


def required_model_unavailable(stage: str) -> RequiredInferenceError:
    return RequiredInferenceError(
        stage=stage,
        code="model_unavailable",
        status="unavailable",
    )


def required_model_failure(
    stage: str,
    error: ModelClientError,
    *,
    attempts: int = 1,
) -> RequiredInferenceError:
    status = _safe_token(getattr(error, "status", None), "model_error")
    if "timeout" in status or "deadline" in status:
        code = "model_timeout"
    elif status in {"parse_error", "schema_error", "invalid_response"}:
        code = "invalid_response"
    elif status in {"unavailable", "not_configured"}:
        code = "model_unavailable"
    else:
        code = "model_failure"
    return RequiredInferenceError(
        stage=stage,
        code=code,
        status=status,
        attempts=attempts,
    )


def required_invalid_response(
    stage: str,
    *,
    attempts: int = 2,
) -> RequiredInferenceError:
    return RequiredInferenceError(
        stage=stage,
        code="invalid_response",
        status="schema_error",
        attempts=attempts,
    )


def required_timeout(stage: str) -> RequiredInferenceError:
    return RequiredInferenceError(
        stage=stage,
        code="model_timeout",
        status="timeout",
    )


def required_budget_exhausted(stage: str) -> RequiredInferenceError:
    return RequiredInferenceError(
        stage=stage,
        code="budget_exhausted",
        status="model_call_budget",
    )
