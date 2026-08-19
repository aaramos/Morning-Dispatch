"""Unit tests for the community-source auto-enable contract.

Regression for t_00664c58: a topic whose statement asks for social/community
content (e.g. 'a survey of social media showing community results') had all
social sources disabled because DEFAULT_EXPLORE_SOURCE_SELECTION turns them off
and nothing re-enabled them. The fix wires a deterministic community-intent
detector into _seed_profile_with_hints so explicit social interest enables the
relevant adapters — without broadening topics that show no community intent.
"""

from __future__ import annotations

from backend.app.services import profile_patch


SOCIAL = {"reddit", "hacker_news", "youtube", "google_news"}


def _selection(profile):
    return profile.get("source_selection") or {}


def _social_on(profile):
    return {k: v for k, v in _selection(profile).items() if k in SOCIAL and v}


def test_survey_of_social_media_enables_all_social_sources():
    """The real bug statement: 'survey of social media showing community results'."""
    profile = profile_patch._seed_profile_with_hints(
        {"statement": (
            "I want a survey of social media showing community results of "
            "techniques to make inference faster."
        )}
    )
    assert _social_on(profile) == {"reddit": True, "hacker_news": True, "youtube": True, "google_news": True}


def test_named_source_enables_only_that_source():
    """Naming 'hacker news' enables hacker_news only, not the whole social set."""
    profile = profile_patch._seed_profile_with_hints(
        {"statement": "track hacker news threads on open source LLMs"}
    )
    assert _social_on(profile) == {"hacker_news": True}


def test_named_youtube_enables_only_youtube():
    profile = profile_patch._seed_profile_with_hints(
        {"statement": "find youtube channels explaining local inference"}
    )
    assert _social_on(profile) == {"youtube": True}


def test_no_community_intent_does_not_broaden():
    """Topics with no social/community signal keep the existing selection."""
    profile = profile_patch._seed_profile_with_hints(
        {"statement": "track Nvidia and Samsung for HBM memory"}
    )
    assert _social_on(profile) == {}


def test_community_sources_requested_empty_on_plain_topic():
    assert profile_patch._community_sources_requested("track Nvidia releases") == set()


def test_community_sources_requested_all_for_social_phrase():
    got = profile_patch._community_sources_requested("a survey of social media community results")
    assert got == {"reddit", "hacker_news", "youtube", "google_news"}


def test_crowd_is_word_boundary_so_crowded_does_not_fire():
    """'crowd' is a community signal, but 'crowded'/'crowdsourcing' must not fire."""
    assert profile_patch._community_sources_requested("a crowd of users")
    assert not profile_patch._community_sources_requested("crowded city traffic")
    assert not profile_patch._community_sources_requested("crowdsourcing platform")
