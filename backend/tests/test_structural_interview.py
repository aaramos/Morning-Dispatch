"""Unit tests for structural interview identity and bounded replanning deduplication."""

from __future__ import annotations

import json
import pytest
from backend.agents.research.planner import plan_next_action
from backend.agents.research.types import PlannerActionKind, UncertaintyKind
from backend.app.db.database import init_database
from backend.app.db.research import create_research_session, save_uncertainty


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_structural_interview.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_structural_deduplication_blocks_different_key_paraphrase():
    session = create_research_session("AI research", {})
    sid = session["session_id"]

    # Pre-populate resolved uncertainty with purpose_key "depth_preference:depth"
    from backend.agents.research.types import ResearchUncertainty, UncertaintyState
    existing_unc = ResearchUncertainty(
        id="unc_depth_1",
        kind=UncertaintyKind.DEPTH_PREFERENCE,
        target="depth",
        purpose_key="depth_preference:depth",
        question="Want a deep dive?",
        reason="Filtering",
        expected_information_gain=0.8,
        state=UncertaintyState.ANSWERED,
        answer="Yes deep dive",
    )
    save_uncertainty(sid, existing_unc)

    calls = 0

    async def mock_llm_paraphrased_repeat(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        # The model changes the id, target, key, and wording. The semantic kind
        # still identifies the already-answered information need.
        return json.dumps({
            "action": "ask",
            "uncertainty": {
                "id": "unc_depth_999",
                "kind": "depth_preference",
                "target": "technical background coverage",
                "purpose_key": "totally_new_model_key",
                "question": "Should we include comprehensive technical background?",
                "reason": "Filtering",
                "expected_information_gain": 0.8,
            },
        })

    action = await plan_next_action(
        session_id=sid,
        statement="AI research",
        profile={},
        resolved_uncertainty_ids=["unc_depth_1", "depth_preference:depth"],
        llm_call=mock_llm_paraphrased_repeat,
    )

    # One bounded replan is allowed. Exhaustion is explicit and never invents a
    # start_build decision on the model's behalf.
    assert calls == 2
    assert action.action_kind == PlannerActionKind.REPORT_BLOCKER
    assert action.metrics["stop_reason"] == "duplicate_uncertainty"
    assert action.metrics["event_type"] == "question_blocked_duplicate"
    assert "duplicate question was blocked" in action.summary.lower()
