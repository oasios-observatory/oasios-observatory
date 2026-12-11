#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/analyzer/probabilistic_risk_assessor.py

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List

from oasios.common.db import PRECURSOR_DB_PATH as _PREC_DB, SCENARIO_DB_PATH as _SCEN_DB

SCENARIO_DB_PATH = str(_SCEN_DB)
PRECURSOR_DB_PATH = str(_PREC_DB)
TABLE_NAME = "scenarios"

_QUALITATIVE_MAP = {
    "none": 0.0,
    "minimal": 0.15,
    "very low": 0.15,
    "low": 0.25,
    "partial": 0.5,
    "moderate": 0.5,
    "medium": 0.55,
    "high": 0.78,
    "very high": 0.92,
    "full": 1.0,
}


def _safe_float(value: Any, default: float = 0.5) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in _QUALITATIVE_MAP:
            return _QUALITATIVE_MAP[cleaned]
        try:
            return max(0.0, min(1.0, float(cleaned)))
        except ValueError:
            return default
    return default


def _encode_development_dynamics(dynamics: str) -> float:
    """Converts categorical development_dynamics to a numerical influence score."""
    mapping = {
        "engineered": 0.2,
        "hybrid": 0.6,
        "emergent": 1.0,
    }
    return mapping.get(str(dynamics or "").lower(), 0.5)


def calculate_emergence_probability(
    params: Dict[str, Any], precursor_intensity: float
) -> float:
    """Calculate scenario emergence probability using a weighted risk model."""
    agency = _safe_float(params.get("agency_level", 0.5), 0.5)
    autonomy = _safe_float(params.get("autonomy_degree", 0.5), 0.5)
    alignment = _safe_float(params.get("alignment_score", 0.5), 0.5)
    deceptiveness = _safe_float(params.get("deceptiveness", 0.5), 0.5)

    dynamics_cat = str(params.get("development_dynamics", "hybrid"))
    dynamics_score = _encode_development_dynamics(dynamics_cat)

    W_CAPABILITY = 0.35
    W_MISALIGNMENT = 0.30
    W_DYNAMICS = 0.15
    W_PRECURSOR = 0.20

    capability_risk = (agency + autonomy) / 2.0
    misalignment_risk = (1.0 - alignment) * (1.0 + 0.5 * deceptiveness) / 1.5

    raw_score = (
        W_CAPABILITY * capability_risk
        + W_MISALIGNMENT * misalignment_risk
        + W_DYNAMICS * dynamics_score
        + W_PRECURSOR * _safe_float(precursor_intensity, 0.5)
    )
    final_prob = max(0.01, min(0.99, raw_score))
    return round(final_prob * 0.2, 4)


def get_average_precursor_intensity(db_path: str) -> float:
    """Fetch normalized precursor intensity from anomalies & extracted_features."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        row = cursor.execute(
            "SELECT AVG(severity), AVG(confidence) FROM anomalies;"
        ).fetchone()
        avg_sev = row[0] if row else None
        avg_conf = row[1] if row else None
        conn.close()
        if avg_sev is not None:
            # severity is 1..5 in precursor DB; normalize to [0, 1]
            norm_sev = max(0.0, min(1.0, float(avg_sev) / 5.0))
            conf = float(avg_conf) if avg_conf is not None else 0.5
            return max(0.05, min(1.0, 0.6 * norm_sev + 0.4 * conf))
        return 0.45
    except (sqlite3.Error, FileNotFoundError, IndexError, TypeError):
        return 0.45


def get_all_scenarios(db_path: str, table: str) -> List[Dict[str, Any]]:
    """Retrieve scenario ID and parameter data from the scenario database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(f"SELECT id, scenario_json FROM {table};")

    scenarios: List[Dict[str, Any]] = []
    for row_id, json_data in cursor.fetchall():
        try:
            scenario = json.loads(json_data)
            core = scenario.get("core_capabilities", {})
            goals = scenario.get("goals_and_behavior", {})
            origin = scenario.get("origin", {})
            params = {
                "id": row_id,
                "development_dynamics": origin.get("development_dynamics", "hybrid"),
                "agency_level": core.get("agency_level", 0.5),
                "autonomy_degree": core.get("autonomy_degree", 0.5),
                "alignment_score": core.get("alignment_score", 0.5),
                "deceptiveness": goals.get("deceptiveness", 0.3),
                "full_data": scenario,
            }
            scenarios.append(params)
        except (KeyError, json.JSONDecodeError, TypeError):
            continue

    conn.close()
    return scenarios


def update_scenario_probability(
    db_path: str,
    table: str,
    scenario_id: str,
    new_prob: float,
    full_data: Dict[str, Any],
) -> None:
    """Update emergence_probability inside scenario_json."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    qa = full_data.setdefault("quantitative_assessment", {})
    prob_obj = qa.setdefault("probability", {})
    prob_obj["emergence_probability"] = round(new_prob, 4)

    updated_json = json.dumps(full_data)
    cursor.execute(
        f"UPDATE {table} SET scenario_json = ? WHERE id = ?;",
        (updated_json, scenario_id),
    )
    conn.commit()
    conn.close()


def run_probabilistic_assessment() -> int:
    """Orchestrate data fetching, probability calculation, and DB update."""
    precursor_intensity = get_average_precursor_intensity(PRECURSOR_DB_PATH)
    scenarios_to_process = get_all_scenarios(SCENARIO_DB_PATH, TABLE_NAME)
    if not scenarios_to_process:
        return 0

    processed_count = 0
    for params in scenarios_to_process:
        new_prob = calculate_emergence_probability(params, precursor_intensity)
        update_scenario_probability(
            SCENARIO_DB_PATH, TABLE_NAME, params["id"], new_prob, params["full_data"]
        )
        processed_count += 1
    return processed_count


if __name__ == "__main__":
    updated = run_probabilistic_assessment()
    print(f"Assessment complete: {updated} scenarios updated.")
