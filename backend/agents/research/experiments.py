"""Champion/challenger experiment manager for versioned strategy testing."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from backend.agents.research.types import SearchStrategyVersion


class StrategyExperimentManager:
    """Manages active champion and candidate challenger strategy versions for a topic."""

    def __init__(self) -> None:
        self._champions: Dict[str, SearchStrategyVersion] = {}
        self._challengers: Dict[str, SearchStrategyVersion] = {}

    def register_champion(self, topic_id: str, strategy: SearchStrategyVersion) -> None:
        self._champions[topic_id] = strategy

    def register_challenger(self, topic_id: str, challenger: SearchStrategyVersion) -> None:
        self._challengers[topic_id] = challenger

    def get_champion(self, topic_id: str) -> Optional[SearchStrategyVersion]:
        return self._champions.get(topic_id)

    def evaluate_challenger_promotion(
        self,
        topic_id: str,
        champion_eval_score: float,
        challenger_eval_score: float,
    ) -> Tuple[bool, Optional[SearchStrategyVersion]]:
        """Promote challenger only if challenger score consistently outperforms champion score."""
        challenger = self._challengers.get(topic_id)
        if not challenger:
            return False, None

        if challenger_eval_score > champion_eval_score + 0.1:
            # Promote challenger to champion
            self._champions[topic_id] = challenger
            self._challengers.pop(topic_id, None)
            return True, challenger

        return False, None
