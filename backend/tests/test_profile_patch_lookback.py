"""Unit tests for the lookback-window preservation contract.

The refinement agent emits a profile patch that may include a `lookback_hours`
field carrying its *inferred* default recency (typically 168h / 7 days). The
merge must never let that inferred default silently narrow an explicit window
the user asked for in their own statement/answers (e.g. 'last 14 days' -> 336h).

Regression for t_56bf7ad3: user's explicit lookback was being clobbered by the
agent's inferred value. Contract: an explicit user window is a protected
constraint.
"""

from __future__ import annotations

from backend.app.services import profile_patch


def _profile(**overrides):
    base = {
        "statement": "Track Nvidia and Samsung for HBM memory",
        "scope": "HBM memory competition",
        "keywords": ["HBM", "memory"],
        "source_selection": {"web_search": True},
    }
    base.update(overrides)
    return base


def test_explicit_user_lookback_in_statement_preserved_over_agent_lookback():
    """User says 'last 14 days' (336h); agent patch says 168h -> keep 336h."""
    profile = _profile(
        statement="Tracking meaningful releases of open weight LLM models over last 14 days",
        lookback_hours=336,
    )
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"recency_weighting": "recent", "lookback_hours": 168},
    )
    assert merged["lookback_hours"] == 336


def test_explicit_user_lookback_in_statement_preserved_when_patch_omits_lookback():
    """Agent patch without lookback_hours leaves the parsed 336 intact."""
    profile = _profile(
        statement="Tracking releases over last 14 days",
        lookback_hours=336,
    )
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"recency_weighting": "recent"},
    )
    assert merged["lookback_hours"] == 336


def test_explicit_user_lookback_from_user_text_preserved_over_agent_lookback():
    """Window expressed in the follow-up user_text is also protected."""
    profile = _profile(lookback_hours=336)
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"lookback_hours": 168},
        user_text="keep it to over last 14 days",
    )
    assert merged["lookback_hours"] == 336


def test_agent_inferred_lookback_applied_when_user_gave_no_explicit_window():
    """No explicit user window -> agent-inferred default still applies."""
    profile = _profile(statement="Track HBM memory competition")
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"recency_weighting": "recent", "lookback_hours": 168},
    )
    assert merged["lookback_hours"] == 168


def test_no_user_window_default_lookback_unchanged():
    """Existing topics with no explicit user window keep 168 default."""
    profile = _profile(statement="Track LLM releases", lookback_hours=168)
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"recency_weighting": "recent", "lookback_hours": 168},
    )
    assert merged["lookback_hours"] == 168


def test_short_user_window_also_protected():
    """'last 72 hours' (72) survives an agent patch that says 168h."""
    profile = _profile(
        statement="Track releases over last 72 hours",
        lookback_hours=72,
    )
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"recency_weighting": "recent", "lookback_hours": 168},
    )
    assert merged["lookback_hours"] == 72


def test_year_user_window_protected():
    """'last year' (8760) survives an agent patch that says 168h."""
    profile = _profile(
        statement="Track releases over the past year",
        lookback_hours=8760,
    )
    merged = profile_patch._merge_agent_profile_patch(
        profile,
        {"recency_weighting": "last_year", "lookback_hours": 168},
    )
    assert merged["lookback_hours"] == 8760
