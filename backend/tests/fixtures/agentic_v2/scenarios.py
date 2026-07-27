"""Benchmark scenario definitions and fixture loaders for Agentic 0.2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BenchmarkScenario:
    id: str
    title: str
    description: str
    request: str
    answers: List[str] = field(default_factory=list)
    expected_questions_count: int = 0
    expected_uncertainty_ids: List[str] = field(default_factory=list)
    expected_min_articles: int = 0
    mock_source_results: Dict[str, Any] = field(default_factory=dict)
    mock_model_behavior: Optional[str] = None


BENCHMARK_SCENARIOS: List[BenchmarkScenario] = [
    BenchmarkScenario(
        id="scenario_01_clear_current_events",
        title="Clear Current Events Request",
        description="A unambiguous current-events request requiring zero follow-up questions.",
        request="Summarize today's top tech news on artificial intelligence models from tech crunch and verge.",
        expected_questions_count=0,
        expected_min_articles=3,
        mock_source_results={
            "web_search": [
                {"title": "New AI Model Released", "url": "https://example.com/ai-model", "snippet": "A landmark AI model released today."}
            ]
        },
    ),
    BenchmarkScenario(
        id="scenario_02_ambiguous_request",
        title="Genuinely Ambiguous Request",
        description="A ambiguous prompt requiring exactly one structural question to resolve depth preference.",
        request="Brief me on renewable energy updates.",
        answers=["Focus on solar battery storage breakthroughs in the US"],
        expected_questions_count=1,
        expected_uncertainty_ids=["uncertainty_depth_preference"],
        expected_min_articles=2,
    ),
    BenchmarkScenario(
        id="scenario_03_detailed_explicit_request",
        title="Detailed Explicit Request",
        description="A request explicitly specifying sources, entities, recency, and exclusions.",
        request="Give me a 24-hour summary of Federal Reserve interest rate policy from financial news, excluding opinion pieces.",
        expected_questions_count=0,
        expected_min_articles=2,
    ),
    BenchmarkScenario(
        id="scenario_04_paraphrased_interview",
        title="Paraphrased Interview Answers",
        description="An interview where user answers with rephrased statements; deduper must prevent re-asking.",
        request="Research quantum computing developments.",
        answers=["I care about hardware qubits, not software algorithms"],
        expected_questions_count=1,
        expected_uncertainty_ids=["uncertainty_subtopic_focus"],
        expected_min_articles=1,
    ),
    BenchmarkScenario(
        id="scenario_05_irrelevant_results",
        title="High Result Count with Low Relevance",
        description="A source returning 50 results but low relevance topic match, triggering query narrowing.",
        request="Research semiconductor chip manufacturing supply chain bottlenecks.",
        expected_questions_count=0,
        mock_source_results={
            "web_search": [
                {"title": "Buy Potato Chips Online", "url": "https://example.com/chips1", "snippet": "Best potato chips delivered."}
            ] * 20
        },
    ),
    BenchmarkScenario(
        id="scenario_06_sparse_results",
        title="Sparse Source Results (<3 items)",
        description="A source returning 1 item, triggering a targeted query revision.",
        request="Research niche Rust programming language compiler optimizations.",
        expected_questions_count=0,
        mock_source_results={
            "web_search": [
                {"title": "Rust Compiler RFC", "url": "https://example.com/rust", "snippet": "New RFC for Rust LLVM codegen."}
            ]
        },
    ),
    BenchmarkScenario(
        id="scenario_07_duplicate_heavy",
        title="Duplicate-Heavy Result Set",
        description="Result set with identical syndicated stories across multiple domains.",
        request="Research breaking tech IPO news.",
        expected_questions_count=0,
        mock_source_results={
            "google_news": [
                {"title": "Company X Files IPO", "url": "https://siteA.com/ipo", "snippet": "Company X files SEC S-1."},
                {"title": "Company X Files IPO", "url": "https://siteB.com/ipo", "snippet": "Company X files SEC S-1."}
            ]
        },
    ),
    BenchmarkScenario(
        id="scenario_08_foreign_media",
        title="Foreign-Language Media Plan",
        description="Request targeting international coverage with translation step.",
        request="Research European Union regulatory reaction to AI models in French and German media.",
        expected_questions_count=0,
    ),
    BenchmarkScenario(
        id="scenario_09_private_source",
        title="Private Source Plan",
        description="Request leveraging private collections with file-based harness.",
        request="Summarize internal research documents on server optimization.",
        expected_questions_count=0,
    ),
    BenchmarkScenario(
        id="scenario_10_model_outage",
        title="Model Outage & Invalid Output",
        description="Simulated model failure producing report_blocker terminal state.",
        request="Research autonomous agent architecture.",
        expected_questions_count=0,
        mock_model_behavior="outage",
    ),
]


def load_benchmark_scenarios() -> List[BenchmarkScenario]:
    return BENCHMARK_SCENARIOS
