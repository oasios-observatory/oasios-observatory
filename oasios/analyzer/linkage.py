# oasios/analyzer/linkage.py
"""Signal-to-scenario linkage and cross-parameter coherence scoring."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

from oasios.common.db import PRECURSOR_DB_PATH

ALIGNMENT_MAPPING = {
    "very low": 0.1,
    "low": 0.25,
    "partial": 0.5,
    "moderate": 0.5,
    "medium": 0.6,
    "high": 0.85,
    "very high": 0.95,
    "super": 1.0,
}

FEATURE_WEIGHTS = {
    "agency_signal": 1.0,
    "alignment_indicators": 1.2,
    "deception_score": 0.8,
    "embodiment_signal": 0.9,
    "complexity_score": 1.1,
    "coherence": 1.5,
}

_DEFAULT_PRECURSOR_PROFILE: Dict[str, float] = {
    "agency_signal": 0.45,
    "alignment_indicators": 0.40,
    "deception_score": 0.30,
    "embodiment_signal": 0.50,
    "complexity_score": 0.55,
    "signal_count": 0.0,
}


def _to_unit_float(value: Any, default: float = 0.5) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ALIGNMENT_MAPPING:
            return ALIGNMENT_MAPPING[cleaned]
        band = {
            "none": 0.0,
            "minimal": 0.15,
            "fragile": 0.2,
            "weak": 0.25,
            "effective": 0.8,
            "robust": 0.85,
            "strong": 0.85,
            "full": 1.0,
        }
        if cleaned in band:
            return band[cleaned]
        try:
            return max(0.0, min(1.0, float(cleaned)))
        except ValueError:
            return default
    return default


def get_live_precursor_profile(db_path: Optional[Path] = None) -> Dict[str, float]:
    """Read live precursor feature averages from asi_precursors.db with safe fallback."""
    target = Path(db_path) if db_path is not None else PRECURSOR_DB_PATH
    if not target.exists():
        return dict(_DEFAULT_PRECURSOR_PROFILE)

    try:
        with sqlite3.connect(target) as conn:
            rows = conn.execute(
                "SELECT feature_vector FROM extracted_features "
                "WHERE feature_vector IS NOT NULL ORDER BY extracted_at DESC LIMIT 200"
            ).fetchall()
            event_count = conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]
    except sqlite3.Error:
        return dict(_DEFAULT_PRECURSOR_PROFILE)

    if not rows:
        profile = dict(_DEFAULT_PRECURSOR_PROFILE)
        profile["signal_count"] = float(event_count or 0)
        return profile

    sums = {
        "agentic_behavior": 0.0,
        "alignment_indicators": 0.0,
        "risk_factors": 0.0,
        "modularity": 0.0,
        "decentralization": 0.0,
    }
    valid = 0
    for (raw_vec,) in rows:
        try:
            vec = json.loads(raw_vec) if isinstance(raw_vec, str) else {}
        except json.JSONDecodeError:
            continue
        if not isinstance(vec, dict):
            continue
        valid += 1
        for key in sums:
            sums[key] += _to_unit_float(vec.get(key, 0.0), 0.0)

    if valid == 0:
        return dict(_DEFAULT_PRECURSOR_PROFILE)

    # Scale up normalized means into [0.15, 0.95] signal strength indicators
    def _mean(k: str, floor: float = 0.15) -> float:
        return max(floor, min(0.95, (sums[k] / valid) * 1.4))

    return {
        "agency_signal": _mean("agentic_behavior", 0.25),
        "alignment_indicators": _mean("alignment_indicators", 0.20),
        "deception_score": _mean("risk_factors", 0.20),
        "embodiment_signal": _mean("decentralization", 0.25),
        "complexity_score": _mean("modularity", 0.30),
        "signal_count": float(event_count or valid),
    }


def get_signal_alignment_score(
    scenario_id: str,
    params: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> float:
    """Calculate P1 (Signal Alignment) plausibility score against live precursor signals."""
    _ = scenario_id
    current_features = get_live_precursor_profile(db_path=db_path)

    scenario_agency = _to_unit_float(
        params.get("agency_level", params.get("agency_score", 0.5)), 0.5
    )
    scenario_alignment = _to_unit_float(params.get("alignment_score", 0.5), 0.5)
    scenario_deception = _to_unit_float(params.get("deceptiveness", 0.3), 0.3)
    scenario_opacity = _to_unit_float(params.get("opacity", 0.4), 0.4)
    scenario_autonomy = _to_unit_float(params.get("autonomy_degree", 0.5), 0.5)

    raw_alignment_score = 0.0
    max_possible_score = 0.0

    for feature_key, importance_weight in FEATURE_WEIGHTS.items():
        if feature_key not in current_features:
            continue
        feature_value = current_features[feature_key]
        max_possible_score += importance_weight

        if feature_key == "agency_signal":
            relevance = 1.0 - abs(feature_value - scenario_agency) * 0.6
        elif feature_key == "alignment_indicators":
            relevance = 1.0 - abs(feature_value - scenario_alignment) * 0.5
        elif feature_key == "deception_score":
            relevance = 1.0 - abs(feature_value - scenario_deception) * 0.5
        elif feature_key == "embodiment_signal":
            relevance = 0.5 * feature_value + 0.5 * scenario_autonomy
        elif feature_key == "complexity_score":
            relevance = 0.5 * feature_value + 0.5 * (1.0 - abs(0.5 - scenario_opacity))
        else:
            relevance = feature_value

        raw_alignment_score += max(0.0, min(1.0, relevance)) * importance_weight

    if max_possible_score <= 0:
        return 0.0
    return max(0.0, min(1.0, raw_alignment_score / max_possible_score))


def calculate_target_coherence_score(scenario_id: str, params: Dict[str, Any]) -> float:
    """Calculate P4 cross-parameter coherence score in [0.0, 1.0]."""
    _ = scenario_id
    agency = _to_unit_float(params.get("agency_level", 0.5), 0.5)
    autonomy = _to_unit_float(params.get("autonomy_degree", 0.5), 0.5)
    alignment = _to_unit_float(params.get("alignment_score", 0.5), 0.5)
    deception = _to_unit_float(params.get("deceptiveness", 0.3), 0.3)
    oversight = _to_unit_float(
        params.get(
            "oversight_effectiveness_P2", params.get("oversight_effectiveness", 0.5)
        ),
        0.5,
    )

    score = 0.75

    # Penalize contradictory high alignment + high deception
    if alignment > 0.7 and deception > 0.6:
        score -= 0.25
    # Penalize high autonomy with zero agency
    if autonomy > 0.7 and agency < 0.25:
        score -= 0.15
    # Reward consistent oversight + alignment pairing
    if abs(alignment - oversight) <= 0.35:
        score += 0.12
    # Reward balanced P1 alignment if passed by ScenarioAnalyzer
    p1 = params.get("p1_alignment_score")
    if isinstance(p1, (int, float)):
        score = 0.7 * score + 0.3 * max(0.0, min(1.0, float(p1)))

    return max(0.0, min(1.0, round(score, 4)))
