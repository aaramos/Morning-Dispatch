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
    expected_questions_count: int = 1
    expected_uncertainty_ids: List[str] = field(default_factory=list)
    expected_min_articles: int = 0
    mock_source_results: Dict[str, Any] = field(default_factory=dict)
    mock_model_behavior: Optional[str] = None
    source_names: List[str] = field(default_factory=lambda: ["web_search"])
    expected_query_revisions: int = 0
    expected_retry_scope: str = "none"
    expected_duplicate_count: int = 0


@dataclass(frozen=True)
class LiveSourceScenario:
    """A safe, public-source prompt used by the production qualification matrix."""

    id: str
    statement: str
    hacker_news_query: str
    target_items: int = 3
    candidate_limit: int = 8
    required_source_recovery: bool = False
    required_source_min_items: Dict[str, int] = field(default_factory=dict)


def _fixture_items(
    label: str,
    *,
    count: int = 5,
    score: float = 0.9,
    shared_title: str | None = None,
) -> List[Dict[str, Any]]:
    slug = label.lower().replace(" ", "-")
    return [
        {
            "title": shared_title or f"{label} angle{index + 1}",
            "url": f"https://{slug}.example/{index + 1}",
            "snippet": (
                f"{label} primary evidence with current facts "
                f"facet{index + 1} signal{index + 1} finding{index + 1} "
                f"perspective{index + 1} evidencepath{index + 1}."
            ),
            "score": score,
        }
        for index in range(count)
    ]


BENCHMARK_SCENARIOS: List[BenchmarkScenario] = [
    BenchmarkScenario(
        id="scenario_01_clear_current_events",
        title="Clear Current Events Request",
        description="A clear current-events interest that still receives one goal-setting question.",
        request="Summarize today's top tech news on artificial intelligence models from tech crunch and verge.",
        answers=["Help me identify the releases that are meaningful enough to track."],
        expected_questions_count=1,
        expected_min_articles=3,
        mock_source_results={
            "web_search": _fixture_items("artificial intelligence models"),
        },
        source_names=["web_search"],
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
        mock_source_results={
            "web_search": _fixture_items("solar battery storage breakthroughs"),
        },
        source_names=["web_search"],
    ),
    BenchmarkScenario(
        id="scenario_03_detailed_explicit_request",
        title="Detailed Explicit Request",
        description="A detailed request that receives one question about its intended decision.",
        request="Give me a 24-hour summary of Federal Reserve interest rate policy from financial news, excluding opinion pieces.",
        answers=["I need to understand whether near-term policy expectations changed."],
        expected_questions_count=1,
        expected_min_articles=2,
        mock_source_results={
            "google_news": _fixture_items("Federal Reserve interest rate policy"),
        },
        source_names=["google_news"],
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
        mock_source_results={
            "web_search": _fixture_items("quantum hardware qubits"),
        },
        source_names=["web_search"],
    ),
    BenchmarkScenario(
        id="scenario_05_irrelevant_results",
        title="High Result Count with Low Relevance",
        description="A source returning 50 results but low relevance topic match, triggering query narrowing.",
        request="Research semiconductor chip manufacturing supply chain bottlenecks.",
        answers=["Prioritize bottlenecks likely to affect production over the next year."],
        expected_questions_count=1,
        mock_source_results={
            "web_search": {
                "initial": [
                    {
                        "title": "Buy Potato Chips Online",
                        "url": "https://example.com/chips1",
                        "snippet": "Best potato chips delivered.",
                        "score": 0.05,
                    }
                ]
                * 20,
                "revised": _fixture_items(
                    "semiconductor manufacturing supply chain",
                ),
            }
        },
        source_names=["web_search"],
        expected_query_revisions=1,
    ),
    BenchmarkScenario(
        id="scenario_06_sparse_results",
        title="Sparse Source Results (<3 items)",
        description="A source returning 1 item, triggering a targeted query revision.",
        request="Research niche Rust programming language compiler optimizations.",
        answers=["I want implementation techniques I can apply to compiler performance work."],
        expected_questions_count=1,
        expected_min_articles=3,
        mock_source_results={
            "web_search": _fixture_items("Rust compiler optimization"),
            "academic": {
                "empty_until_call": 3,
                "results": _fixture_items("Rust LLVM codegen research"),
            },
        },
        source_names=["web_search", "academic"],
        expected_query_revisions=2,
        expected_retry_scope="source_only",
    ),
    BenchmarkScenario(
        id="scenario_07_duplicate_heavy",
        title="Duplicate-Heavy Result Set",
        description="Result set with identical syndicated stories across multiple domains.",
        request="Research breaking tech IPO news.",
        answers=["Help me identify filings or developments that materially change the IPO outlook."],
        expected_questions_count=1,
        expected_min_articles=1,
        mock_source_results={
            "google_news": _fixture_items(
                "breaking tech IPO",
                shared_title="Company X Files IPO",
            ),
        },
        source_names=["google_news"],
        expected_duplicate_count=4,
    ),
    BenchmarkScenario(
        id="scenario_08_foreign_media",
        title="Foreign-Language Media Plan",
        description="Request targeting international coverage with translation step.",
        request="Research European Union regulatory reaction to AI models in French and German media.",
        answers=["Compare where French and German policy reactions materially diverge."],
        expected_questions_count=1,
        expected_min_articles=2,
        mock_source_results={
            "foreign_media": _fixture_items("EU AI regulation French German media"),
        },
        source_names=["foreign_media"],
    ),
    BenchmarkScenario(
        id="scenario_09_private_source",
        title="Private Source Plan",
        description="Request leveraging private collections with file-based harness.",
        request="Summarize internal research documents on server optimization.",
        answers=["Extract changes that could reduce latency in our current deployment."],
        expected_questions_count=1,
        expected_min_articles=2,
        mock_source_results={
            "collections": _fixture_items("internal server optimization"),
        },
        source_names=["collections"],
    ),
    BenchmarkScenario(
        id="scenario_10_model_outage",
        title="Model Outage & Invalid Output",
        description="Simulated model failure producing report_blocker terminal state.",
        request="Research autonomous agent architecture.",
        expected_questions_count=0,
        mock_model_behavior="outage",
        source_names=["web_search"],
    ),
]


LIVE_SOURCE_SCENARIOS: tuple[LiveSourceScenario, ...] = (
    LiveSourceScenario(
        id="live_ai_agents",
        statement="Current open-source AI agent framework releases and evaluations",
        hacker_news_query="AI agents",
    ),
    LiveSourceScenario(
        id="live_small_models",
        statement="Current small language model launches and on-device AI updates",
        hacker_news_query="small language models",
    ),
    LiveSourceScenario(
        id="live_retrieval",
        statement="Current retrieval augmented generation product and research updates",
        hacker_news_query="RAG evaluation",
    ),
    LiveSourceScenario(
        id="live_coding_agents",
        statement="Current AI coding agent launches and reliability evaluations",
        hacker_news_query="coding agents",
    ),
    LiveSourceScenario(
        id="live_inference",
        statement="Current language model inference platform and optimization updates",
        hacker_news_query="LLM inference",
    ),
    LiveSourceScenario(
        id="live_multimodal",
        statement="Current multimodal AI model launches and benchmark results",
        hacker_news_query="multimodal models",
    ),
    LiveSourceScenario(
        id="live_ai_safety",
        statement="Current AI safety policy, evaluation, and red teaming news",
        hacker_news_query="AI safety",
    ),
    LiveSourceScenario(
        id="live_robotics",
        statement="Current robotics foundation model and embodied AI announcements",
        hacker_news_query="robotics AI",
    ),
    LiveSourceScenario(
        id="live_accelerators",
        statement="Current AI accelerator launches and machine learning systems news",
        hacker_news_query="AI chips",
    ),
    LiveSourceScenario(
        id="live_cybersecurity",
        statement="Current autonomous cybersecurity agent releases and security news",
        hacker_news_query="cybersecurity agents",
    ),
    LiveSourceScenario(
        id="live_hn_recovery_drill",
        statement="Current open-source AI agent framework releases and evaluations",
        hacker_news_query="AI agents",
        target_items=3,
        required_source_recovery=True,
        required_source_min_items={"hacker_news": 2},
    ),
)


def load_benchmark_scenarios() -> List[BenchmarkScenario]:
    return BENCHMARK_SCENARIOS


def load_live_source_scenarios() -> List[LiveSourceScenario]:
    return list(LIVE_SOURCE_SCENARIOS)
