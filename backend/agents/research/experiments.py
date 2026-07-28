"""Durable paired champion/challenger strategy experiments."""

from __future__ import annotations

from statistics import mean
from typing import Dict, Optional, Tuple

from backend.agents.research.evaluator import (
    evaluation_has_experiment_evidence,
    evaluation_score,
)
from backend.agents.research.types import BriefEvaluation, SearchStrategyVersion
from backend.app.db.research import (
    activate_strategy_version,
    create_strategy_experiment,
    get_active_strategy_experiment,
    get_active_strategy_version,
    get_strategy_version,
    list_strategy_experiment_results,
    save_strategy_experiment_result,
    save_strategy_version,
    update_strategy_experiment_status,
)


class StrategyExperimentManager:
    """Manage persisted paired comparisons and conservative promotion."""

    def __init__(
        self,
        *,
        min_evaluations: int = 3,
        min_improvement: float = 0.05,
    ) -> None:
        if not 2 <= int(min_evaluations) <= 20:
            raise ValueError("min_evaluations must be between 2 and 20")
        if not 0.0 <= float(min_improvement) <= 0.5:
            raise ValueError("min_improvement must be between 0 and 0.5")
        self.min_evaluations = int(min_evaluations)
        self.min_improvement = float(min_improvement)
        self._pending_champions: Dict[str, SearchStrategyVersion] = {}

    def register_champion(
        self,
        topic_id: str,
        strategy: SearchStrategyVersion,
    ) -> None:
        if strategy.topic_id != topic_id:
            raise ValueError("Champion topic does not match")
        strategy.is_active = True
        save_strategy_version(strategy)
        self._pending_champions[topic_id] = strategy

    def register_challenger(
        self,
        topic_id: str,
        challenger: SearchStrategyVersion,
    ) -> None:
        if challenger.topic_id != topic_id:
            raise ValueError("Challenger topic does not match")
        champion = self.get_champion(topic_id)
        if champion is None:
            raise ValueError("A champion must exist before registering a challenger")
        challenger.is_active = False
        save_strategy_version(challenger)
        create_strategy_experiment(
            topic_id=topic_id,
            champion_version_id=champion.version_id,
            challenger_version_id=challenger.version_id,
            min_evaluations=self.min_evaluations,
            min_improvement=self.min_improvement,
        )

    def get_champion(self, topic_id: str) -> Optional[SearchStrategyVersion]:
        return get_active_strategy_version(topic_id) or self._pending_champions.get(
            topic_id
        )

    def get_challenger(self, topic_id: str) -> Optional[SearchStrategyVersion]:
        experiment = get_active_strategy_experiment(topic_id)
        if experiment is None:
            return None
        return get_strategy_version(
            topic_id,
            str(experiment["challenger_version_id"]),
        )

    def record_paired_evaluations(
        self,
        topic_id: str,
        *,
        comparison_key: str,
        champion_evaluation: BriefEvaluation,
        challenger_evaluation: BriefEvaluation,
    ) -> None:
        experiment = get_active_strategy_experiment(topic_id)
        if experiment is None:
            raise ValueError("No active strategy experiment")
        if (
            champion_evaluation.exploration_id
            == challenger_evaluation.exploration_id
        ):
            raise ValueError("Paired evaluations must come from separate executions")
        if not (
            evaluation_has_experiment_evidence(champion_evaluation)
            and evaluation_has_experiment_evidence(challenger_evaluation)
        ):
            raise ValueError(
                "Paired evaluations require measured experiment evidence"
            )
        save_strategy_experiment_result(
            topic_id=topic_id,
            champion_version_id=str(experiment["champion_version_id"]),
            challenger_version_id=str(experiment["challenger_version_id"]),
            comparison_key=comparison_key,
            champion_score=evaluation_score(champion_evaluation),
            challenger_score=evaluation_score(challenger_evaluation),
        )

    def record_challenger_evaluation(
        self,
        topic_id: str,
        evaluation: BriefEvaluation,
        *,
        champion_score: float,
    ) -> None:
        """Persist legacy single-sided evidence only when every score is measured."""
        experiment = get_active_strategy_experiment(topic_id)
        if experiment is None:
            return
        if not evaluation_has_experiment_evidence(evaluation):
            raise ValueError(
                "Challenger evaluation requires measured experiment evidence"
            )
        save_strategy_experiment_result(
            topic_id=topic_id,
            champion_version_id=str(experiment["champion_version_id"]),
            challenger_version_id=str(experiment["challenger_version_id"]),
            comparison_key=evaluation.exploration_id,
            champion_score=max(0.0, min(1.0, float(champion_score))),
            challenger_score=evaluation_score(evaluation),
        )

    def evaluate_challenger_promotion(
        self,
        topic_id: str,
        champion_avg_score: float = 0.0,
        min_evaluations: int | None = None,
    ) -> Tuple[bool, Optional[SearchStrategyVersion]]:
        """Promote only after enough comparable runs and a meaningful advantage."""
        experiment = get_active_strategy_experiment(topic_id)
        if experiment is None:
            return False, None
        required_count = max(
            int(experiment["min_evaluations"]),
            int(min_evaluations or 0),
        )
        comparisons = list_strategy_experiment_results(
            str(experiment["challenger_version_id"])
        )
        comparable = [
            row
            for row in comparisons
            if row["champion_version_id"] == experiment["champion_version_id"]
        ]
        if len(comparable) < required_count:
            return False, None
        recent = comparable[-required_count:]
        champion_average = mean(float(row["champion_score"]) for row in recent)
        challenger_average = mean(float(row["challenger_score"]) for row in recent)
        required_baseline = max(float(champion_avg_score), champion_average)
        improvement = challenger_average - required_baseline
        win_count = sum(
            float(row["challenger_score"]) > float(row["champion_score"])
            for row in recent
        )
        meaningful = (
            improvement >= float(experiment["min_improvement"])
            and win_count / len(recent) >= 2 / 3
        )
        if not meaningful:
            return False, None
        challenger = get_strategy_version(
            topic_id,
            str(experiment["challenger_version_id"]),
        )
        if challenger is None:
            update_strategy_experiment_status(
                str(experiment["experiment_id"]),
                "rejected",
            )
            return False, None
        activated = activate_strategy_version(
            topic_id,
            challenger.version_id,
            reason="experiment_promotion",
        )
        if activated is None:
            return False, None
        update_strategy_experiment_status(
            str(experiment["experiment_id"]),
            "promoted",
        )
        return True, activated
