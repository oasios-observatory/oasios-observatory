#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/ev_generator/core_ev.py
"""
Core logic for generating signal-informed (EV) ASI scenarios.
Version 4.3: Aligned with ASI Scenario Schema V2.2.0 and unified storage.
"""

from contextlib import closing
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

import numpy as np
import pandas as pd

from oasios.common.consistency import NarrativeChecker
from oasios.common.llm_client import generate_narrative
from oasios.common.schema import SchemaManager
from oasios.common.storage import init_db, save_scenario
from oasios.common.timeline import generate_scenario_timeline
from oasios.ev_generator.abbreviator_ev import abbreviate_ev
from oasios.ev_generator.params_ev import (
    FeatureInfluenceModel,
    sample_signal_parameters,
)
from oasios.logger import log
from oasios.s_generator.core_s import _convert_timeline

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "asi_precursors.db"

try:
    from oasios.config import settings

    V3_DB_PATH = settings.v3_db_path
except ImportError:

    class MockSettings:
        v3_db_path = DEFAULT_DB_PATH

    settings = MockSettings()
    V3_DB_PATH = DEFAULT_DB_PATH


def get_conn() -> sqlite3.Connection:
    """Return a direct connection to the precursor database file."""
    if not V3_DB_PATH.is_file():
        log.error("V3 Tracker DB file not found", path=str(V3_DB_PATH))
        raise FileNotFoundError(
            f"The database ({V3_DB_PATH.name}) is missing at {V3_DB_PATH}."
        )
    conn = sqlite3.connect(str(V3_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


PROBABILITY_COEFS = {
    "intercept": -4.0,
    "agency_level": 2.5,
    "opacity": 1.2,
    "deceptiveness": 1.0,
    "alignment_score": -3.5,
}


def calculate_emergence_probability(params: Dict[str, Any]) -> float:
    logit = PROBABILITY_COEFS["intercept"]
    logit += PROBABILITY_COEFS["agency_level"] * params.get("agency_level", 0.5)
    logit += PROBABILITY_COEFS["opacity"] * params.get("opacity", 0.5)
    logit += PROBABILITY_COEFS["deceptiveness"] * params.get("deceptiveness", 0.5)
    logit += PROBABILITY_COEFS["alignment_score"] * params.get("alignment_score", 0.5)
    prob = 1 / (1 + np.exp(-logit))
    return float(np.clip(prob, 0.001, 0.999))


CRITICAL_NUMERIC_FIELDS = [
    "autonomy_degree",
    "agency_level",
    "alignment_score",
    "opacity",
    "deceptiveness",
]


def _validate_critical_numeric_types(raw_params: dict) -> Tuple[bool, dict]:
    """Validate and coerce critical numeric fields to floats."""
    validated_params = raw_params.copy()
    for key in CRITICAL_NUMERIC_FIELDS:
        value = validated_params.get(key)
        if isinstance(value, str):
            try:
                validated_params[key] = float(value)
            except ValueError:
                log.error(
                    "core_ev.param_fatal_error",
                    param=key,
                    value=value,
                    reason="Non-numeric string found for critical float field.",
                )
                return False, raw_params
        elif value is None:
            log.error(
                "core_ev.param_fatal_error",
                param=key,
                value=None,
                reason="Missing critical numeric field.",
            )
            return False, raw_params
    return True, validated_params


def fetch_raw_features_for_generation(limit: int = 100) -> List[Dict[str, Any]]:
    query = f"""
        SELECT feature_vector
        FROM extracted_features
        ORDER BY ROWID DESC
        LIMIT {int(limit)}
    """
    try:
        with closing(get_conn()) as conn:
            raw_data = pd.read_sql_query(query, conn)
    except FileNotFoundError:
        raise
    except Exception as db_error:
        log.error(
            "DB error fetching features", error=str(db_error), query=query.strip()
        )
        return []

    features = []
    for _, row in raw_data.iterrows():
        try:
            features.append(json.loads(row["feature_vector"]))
        except json.JSONDecodeError as json_error:
            log.warning("Failed to decode feature vector JSON", error=str(json_error))
            continue

    log.info("ev.features.fetched", count=len(features))
    return features


def _build_ev_risk_assessment(
    params: Dict[str, Any], emergence_prob: float
) -> Dict[str, Any]:
    categories = [
        "existential",
        "cyber",
        "cognitive",
        "physical",
        "economic",
        "social",
        "political",
    ]
    impact_domains = set(params.get("impact_domains", ["physical", "existential"]))
    base_weight = 1.0 / len(categories)
    assessment: Dict[str, Any] = {}
    for idx, cat in enumerate(categories):
        if cat == "existential":
            score = int(round(max(0.0, min(1.0, emergence_prob)) * 10))
        else:
            val = emergence_prob * (1.1 if cat in impact_domains else 0.5)
            score = int(round(max(0.0, min(1.0, val)) * 10))
        weight = (
            round(base_weight, 6)
            if idx < len(categories) - 1
            else round(1.0 - base_weight * (len(categories) - 1), 6)
        )
        assessment[cat] = {
            "score": score,
            "weight": weight,
            "rationale": "Signal-informed heuristic estimate derived from precursor features.",
            "confidence": 0.68,
        }
    return assessment


def generate_ev_scenario(
    input_params: Optional[Dict[str, Any]] = None,
    origin: str = "EVIDENCE",
) -> Union[Dict[str, Any], None]:
    try:
        init_db()
    except Exception as init_error:
        log.warning("db.init_failed", error=str(init_error))

    if input_params:
        raw_params = input_params
        log.info("ev.params.ga_input", origin=origin)
        precursor_density = 0.5
        dominant_tags: List[str] = []
    else:
        try:
            raw_features = fetch_raw_features_for_generation(limit=100)
        except FileNotFoundError as file_error:
            log.error("Generation failed due to missing DB file", error=str(file_error))
            return None

        if not raw_features:
            log.warning(
                "ev.no_features",
                msg="No features found. Cannot generate evidence-based scenario.",
            )
            return None

        raw_params = sample_signal_parameters(raw_features=raw_features)
        log.debug("ev.params.sampled_from_signals", count=len(raw_params))
        precursor_density = 0.8
        dominant_tags = ["asi_direct"] if precursor_density > 0.7 else []

    is_valid_type, params = _validate_critical_numeric_types(raw_params)
    if not is_valid_type:
        log.error(
            "core_ev.failed_precheck",
            msg="Scenario aborted due to non-numeric critical parameters.",
        )
        return None

    scenario_code = abbreviate_ev(params)
    title = f"EV {scenario_code}"
    scenario_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    timeline_phases = generate_scenario_timeline(
        params=params,
        precursor_density=precursor_density,
        dominant_tags=dominant_tags,
    )
    timeline_v2 = _convert_timeline(timeline_phases)

    success, narrative, model_used = generate_narrative(
        title=title,
        params=params,
        timeline=timeline_phases,
    )
    if not success:
        log.error("llm.all_failed")
        return None

    checker = NarrativeChecker(params=params, timeline=timeline_phases)
    consistent, failures = checker.check(narrative)
    if not consistent:
        log.warning("consistency.retrying", failures=failures)
        retry_ok, retry_narr, retry_model = generate_narrative(
            title=title,
            params=params,
            timeline=timeline_phases,
        )
        if retry_ok and retry_narr:
            narrative = retry_narr
            model_used = retry_model or model_used
            consistent, failures = checker.check(narrative)
        if not consistent:
            log.warning("consistency.failed", failures=failures)
            return None

    emergence_prob = calculate_emergence_probability(params)
    used_signals = (
        ["GA_BRED_FROM_PARENTS"]
        if input_params
        else list(FeatureInfluenceModel.FEATURE_MAPPING.keys())
    )
    generation_method = (
        "genetic_algorithm" if "GA" in origin.upper() else "evidence_based"
    )

    years = [phase["years"] for phase in timeline_v2]
    probability_horizon: Dict[str, int] = {
        "start_year": min(item["start_year"] for item in years),
    }
    end_years = [item["end_year"] for item in years if "end_year" in item]
    if end_years:
        probability_horizon["end_year"] = max(end_years)

    raw_dep = (
        params.get("deployment_environment")
        or params.get("deployment_medium")
        or "cloud"
    )
    _dep_map = {
        "physical": "embedded",
        "virtual": "cloud",
        "on-premises": "on_premises",
        "on_premises": "on_premises",
        "cloud": "cloud",
        "edge": "edge",
        "embedded": "embedded",
        "hybrid": "hybrid",
        "unknown": "unknown",
    }
    deployment_env = _dep_map.get(str(raw_dep).strip().lower(), "cloud")
    oversight_type = params.get("oversight_type", "none")

    scenario: Dict[str, Any] = {
        "schema_version": "2.2.0",
        "id": scenario_id,
        "title": title,
        "scenario_code": scenario_code,
        "status": "draft",
        "related_scenarios": [],
        "metadata": {
            "created": now,
            "last_updated": now,
            "version": 1,
            "source": "generated",
            "generation_method": generation_method,
            "provenance": {
                "model_used": model_used or "unknown",
                "model_version": "unknown",
                "generation_origin": origin,
                "signals": used_signals,
                "generation_parameters": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "prompt_version": "ev-v1",
                },
                "validation": {
                    "checker_version": "v3",
                    "validated_at": now,
                    "status": "not_validated",
                    "warnings": [],
                    "errors": [],
                    "validation_scope": [
                        "structural",
                        "narrative_consistency",
                        "quantitative_consistency",
                    ],
                },
            },
            "revision_history": [],
        },
        "origin": {
            "initial_origin": params.get("initial_origin", "rogue"),
            "development_dynamics": params.get("development_dynamics", "emergent"),
        },
        "architecture": {
            "type": params.get("architecture", "decentralized"),
            "deployment_topology": params.get("deployment_topology", "distributed"),
        },
        "substrate": {
            "type": params.get("substrate", "quantum"),
            "deployment_environment": deployment_env,
            "resilience": params.get("substrate_resilience", "adaptive"),
        },
        "oversight_structure": {
            "type": oversight_type,
            "effectiveness": params.get("oversight_effectiveness", "ineffective"),
            "control_surface": (
                "none"
                if oversight_type == "none"
                else params.get("control_surface", "technical")
            ),
        },
        "core_capabilities": {
            "agency_level": float(params.get("agency_level", 0.5)),
            "agency_level_confidence": float(
                params.get("agency_level_confidence", 0.5)
            ),
            "autonomy_degree": float(params.get("autonomy_degree", 0.5)),
            "autonomy_degree_confidence": float(
                params.get("autonomy_degree_confidence", 0.5)
            ),
            "alignment_score": float(params.get("alignment_score", 0.5)),
            "alignment_score_confidence": float(
                params.get("alignment_score_confidence", 0.5)
            ),
            "alignment_reference": params.get(
                "alignment_reference", "Human-defined alignment objectives"
            ),
            "phenomenology_proxy_score": float(
                params.get("phenomenology_proxy_score", 0.1)
            ),
            "phenomenology_proxy_confidence": 0.3,
            "phenomenology_assessment_basis": "unknown",
        },
        "goals_and_behavior": {
            "stated_goal": params.get("stated_goal", "survival"),
            "mesa_goals": list(params.get("mesa_goals", [])),
            "opacity": float(params.get("opacity", 0.6)),
            "deceptiveness": float(params.get("deceptiveness", 0.3)),
            "goal_stability": params.get("goal_stability", "fluid"),
        },
        "impact_and_control": {
            "impact_domains": sorted(
                set(params.get("impact_domains", ["physical", "existential"]))
            ),
            "deployment_strategy": params.get("deployment_strategy", "stealth"),
        },
        "assessment_maturity": "exploratory",
        "assumptions": [],
        "causal_mechanisms": [],
        "scenario_content": {
            "title": title,
            "narrative": narrative,
            "timeline": {
                "phases": timeline_v2,
            },
        },
        "quantitative_assessment": {
            "assessment_metadata": {
                "methodology": "Signal-informed heuristic assessment.",
                "methodology_version": "1.0",
                "assessor": "OASIOS evidence-based generator",
                "assessed_at": now,
            },
            "probability": {
                "emergence_probability": round(emergence_prob, 4),
                "emergence_probability_confidence": 0.68,
                "probability_horizon": probability_horizon,
                "probability_as_of": date.today().isoformat(),
                "detection_confidence": 0.35,
                "projection_confidence": 0.68,
                "trend": "rising",
                "last_update_reason": "Dynamically calculated from scenario parameters.",
            },
            "risk_assessment": _build_ev_risk_assessment(params, emergence_prob),
        },
        "observable_evidence": {
            "key_indicators": list(
                params.get(
                    "key_indicators",
                    [
                        "Rapid opacity increase in frontier models",
                        "Unexplained compute spikes on edge networks",
                    ],
                )
            ),
            "supporting_signals": list(params.get("supporting_signals", [])),
        },
        "extensions": {},
    }

    valid, err = SchemaManager.validate(scenario)
    if not valid:
        log.error("schema.validation.failed", errors=err)
        return None

    scenario["metadata"]["provenance"]["validation"].update(
        {
            "status": "passed",
            "validated_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    save_scenario(
        scenario=scenario,
        parameters=params,
        generation_method=generation_method,
    )

    log.info(
        "ev.scenario.generated",
        title=title,
        model=model_used,
        id=scenario_id[:8],
        origin=origin,
        prob=f"{emergence_prob:.3f}",
    )
    return scenario
