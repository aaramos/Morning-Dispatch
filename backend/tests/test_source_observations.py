"""Unit tests for source observation metrics."""

from __future__ import annotations

import pytest
from backend.agents.research.observations import observe_source_results


def test_observe_empty_results():
    obs = observe_source_results("web_search", [], 120)
    assert obs.result_count == 0
    assert obs.unique_urls == 0
    assert obs.duplicate_rate == 0.0


def test_observe_duplicate_results():
    results = [
        {"url": "https://example.com/a", "score": 0.8},
        {"url": "https://example.com/a", "score": 0.8},
        {"url": "https://example.com/b", "score": 0.6},
    ]
    obs = observe_source_results("google_news", results, 250)
    assert obs.result_count == 3
    assert obs.unique_urls == 2
    assert obs.duplicate_rate == pytest.approx(1 / 3)
