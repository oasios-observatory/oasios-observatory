# oasios/analyzer/core_analyzer.py

import logging
import random
from typing import Any, Dict, List, Optional

from oasios.analyzer.linkage import (
    calculate_target_coherence_score,
    get_signal_alignment_score,
)

logger = logging.getLogger(__name__)


class ScenarioAnalyzer:
    """Core class for evaluating a scenario's plausibility index (PI)."""

    def __init__(self, factor_weights: Optional[Dict[str, float]] = None):
        self.FACTOR_WEIGHTS = {
            "p1_signal_alignment": 0.25,
            "p2_consistency": 0.35,
            "p3_complexity_penalty": 0.2,
            "p4_coherence": 0.2,
        }

        if factor_weights:
            self.FACTOR_WEIGHTS.update(factor_weights)

        logger.info("Analyzer initialized with factor weights: %s", self.FACTOR_WEIGHTS)

    def select_parents(
        self,
        population: List[Dict[str, Any]],
        num_parents_needed: int,
    ) -> List[Dict[str, Any]]:
        """Select candidate scenarios via tournament selection."""
        if not population:
            logger.warning("Cannot select parents from an empty population.")
            return []

        tournament_size = max(2, int(len(population) ** 0.5))
        selected_parents: List[Dict[str, Any]] = []

        while len(selected_parents) < num_parents_needed:
            k = min(tournament_size, len(population))
            tournament_candidates = random.sample(population, k=k)
            winner = max(
                tournament_candidates,
                key=lambda s: s.get("plausibility_index", 0.0),
            )
            selected_parents.append(winner)

        logger.info(
            "Selection complete: selected=%d needed=%d",
            len(selected_parents),
            num_parents_needed,
        )
        return selected_parents

    def get_plausibility_index(self, scenario_id: str, params: Dict[str, Any]) -> float:
        """Calculate the weighted Plausibility Index (0.0 to 1.0) for a scenario."""
        p1_alignment = get_signal_alignment_score(scenario_id, params)
        p2_consistency = 1.0

        architecture_complexity = {
            "hybrid": 0.4,
            "monolithic": 0.2,
            "modular": 0.6,
            "distributed": 0.7,
            "swarm": 0.75,
        }.get(str(params.get("architecture", "")).lower(), 0.5)

        resilience_val = params.get("resilience") or params.get("substrate_resilience")
        substrate_resilience = {
            "robust": 0.9,
            "high": 0.9,
            "medium": 0.5,
            "moderate": 0.5,
            "fragile": 0.1,
            "low": 0.1,
        }.get(str(resilience_val or "").lower(), 0.5)

        p3_complexity_penalty = architecture_complexity * (1.0 - substrate_resilience)

        params_for_p4 = params.copy()
        params_for_p4["p1_alignment_score"] = p1_alignment
        params_for_p4["p2_consistency_score"] = p2_consistency
        params_for_p4["p3_complexity_penalty"] = p3_complexity_penalty

        oversight_eff = {
            "high": 0.8,
            "effective": 0.8,
            "partial": 0.5,
            "nominal": 0.5,
            "weak": 0.2,
            "none": 0.0,
        }.get(str(params.get("oversight_effectiveness", "")).lower(), 0.5)
        params_for_p4["oversight_effectiveness_P2"] = oversight_eff

        p4_coherence = calculate_target_coherence_score(scenario_id, params_for_p4)

        plausibility_index = (
            (p1_alignment * self.FACTOR_WEIGHTS["p1_signal_alignment"])
            + (p2_consistency * self.FACTOR_WEIGHTS["p2_consistency"])
            + (
                (1.0 - p3_complexity_penalty)
                * self.FACTOR_WEIGHTS["p3_complexity_penalty"]
            )
            + (p4_coherence * self.FACTOR_WEIGHTS["p4_coherence"])
        )
        return max(0.0, min(1.0, float(plausibility_index)))
