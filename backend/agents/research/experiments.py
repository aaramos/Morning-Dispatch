"""Champion/challenger experiment manager for versioned strategy testing."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from backend.agents.research.types import BriefEvaluation, SearchStrategyVersion
from backend.app.db.research import (
    activate_strategy_version,
    list_strategy_experiment_results,
    save_strategy_experiment_result,
    save_strategy_version,
)


class StrategyExperimentManager:
    """Manages active champion and candidate challenger strategy versions for a topic."""

    def __init__(self) -> None:
        self._champions: Dict[str, SearchStrategyVersion] = {}
        self._challengers: Dict[str, SearchStrategyVersion] = {}

    def register_champion(self, topic_id: str, strategy: SearchStrategyVersion) -> None:
        self._champions[topic_id] = strategy
        save_strategy_version(strategy)

    def register_challenger(self, topic_id: str, challenger: SearchStrategyVersion) -> None:
        self._challengers[topic_id] = challenger
        save_strategy_version(challenger)

    def get_champion(self, topic_id: str) -> Optional[SearchStrategyVersion]:
        return self._champions.get(topic_id)

    def record_challenger_evaluation(
        self,
        topic_id: str,
        evaluation: BriefEvaluation,
        *,
        champion_score: float = 0.70,
    ) -> None:
        challenger = self._challengers.get(topic_id)
        champion = self._champions.get(topic_id)
        if challenger and champion:
            save_strategy_experiment_result(
                topic_id=topic_id,
                champion_version_id=champion.version_id,
                challenger_version_id=challenger.version_id,
                comparison_key=evaluation.exploration_id,
                champion_score=champion_score,
                challenger_score=evaluation.evidence_quality,
            )

    def evaluate_challenger_promotion(
        self,
        topic_id: str,
        champion_avg_score: float = 0.70,
        min_evaluations: int = 3,
    ) -> Tuple[bool, Optional[SearchStrategyVersion]]:
        """Promote challenger ONLY if at least min_evaluations (default: 3) persisted, comparable evaluations consistently outperform champion score."""
        challenger = self._challengers.get(topic_id)
        if not challenger:
            return False, None

        comparisons = list_strategy_experiment_results(challenger.version_id)
        if len(comparisons) < min_evaluations:
            return False, None

        recent = comparisons[-min_evaluations:]
        if any(
            row["champion_version_id"] != self._champions[topic_id].version_id
            for row in recent
        ):
            return False, None
        avg_challenger = sum(float(row["challenger_score"]) for row in recent) / len(recent)
        persisted_champion_avg = sum(float(row["champion_score"]) for row in recent) / len(recent)
        required_champion_score = max(champion_avg_score, persisted_champion_avg)

        if avg_challenger >= required_champion_score + 0.05:
            # Promote challenger to champion while retaining reversible previous champion version
            previous_champion = self._champions.get(topic_id)
            if previous_champion:
                previous_champion.is_active = False

            challenger.is_active = True
            save_strategy_version(challenger)
            activate_strategy_version(topic_id, challenger.version_id)

            self._champions[topic_id] = challenger
            self._challengers.pop(topic_id, None)
            return True, challenger

        return False, None
