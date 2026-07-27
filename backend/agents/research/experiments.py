"""Champion/challenger experiment manager for versioned strategy testing."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from backend.agents.research.types import BriefEvaluation, SearchStrategyVersion
from backend.app.db.research import activate_strategy_version, save_strategy_version


class StrategyExperimentManager:
    """Manages active champion and candidate challenger strategy versions for a topic."""

    def __init__(self) -> None:
        self._champions: Dict[str, SearchStrategyVersion] = {}
        self._challengers: Dict[str, SearchStrategyVersion] = {}
        self._challenger_evaluations: Dict[str, List[BriefEvaluation]] = {}

    def register_champion(self, topic_id: str, strategy: SearchStrategyVersion) -> None:
        self._champions[topic_id] = strategy

    def register_challenger(self, topic_id: str, challenger: SearchStrategyVersion) -> None:
        self._challengers[topic_id] = challenger
        self._challenger_evaluations[challenger.version_id] = []

    def get_champion(self, topic_id: str) -> Optional[SearchStrategyVersion]:
        return self._champions.get(topic_id)

    def record_challenger_evaluation(self, topic_id: str, evaluation: BriefEvaluation) -> None:
        challenger = self._challengers.get(topic_id)
        if challenger and challenger.version_id in self._challenger_evaluations:
            self._challenger_evaluations[challenger.version_id].append(evaluation)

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

        evals = self._challenger_evaluations.get(challenger.version_id, [])
        if len(evals) < min_evaluations:
            return False, None

        scores = [e.evidence_quality for e in evals[-min_evaluations:]]
        avg_challenger = sum(scores) / len(scores)

        if avg_challenger >= champion_avg_score + 0.05:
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
