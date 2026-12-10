#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#oasios/s_generator/core_s.py

""" OASIOS - Speculative ASI Scenario Generator

Core generation pipeline.

Responsibilities:

1. Initialize database.
2. Sample speculative_mini_v1_1.txt parameters.
3. Validate parameters.
4. Generate scenario title and code.
5. Generate timeline.
6. Generate narrative.
7. Check narrative consistency.
8. Calculate preliminary quantitative assessments.
9. Construct V2.2.0 scenario object.
10. Validate scenario against JSON schema.
11. Record validation results.
12. Persist scenario using unified storage.

Generation method: speculative_mini_v1_1.txt

Schema: ASI Scenario Schema V2.2.0 """

import math
import re
import uuid

from datetime import datetime, timezone, date
from typing import Any, Callable

from oasios.common.consistency import NarrativeChecker
from oasios.common.schema import SchemaManager

from oasios.common.storage import (
    init_db,
    save_scenario,
)

from oasios.common.llm_client import generate_narrative
from oasios.common.timeline import generate_scenario_timeline

from oasios.logger import log

from oasios.s_generator.abbreviator_s import abbreviate
from oasios.s_generator.params_s import sample_parameters


# =============================================================
# CONFIGURATION
# =============================================================

SCHEMA_VERSION = "2.2.0"

GENERATION_METHOD = "speculative_mini_v1_1.txt"

PROMPT_VERSION = "v3"

CHECKER_VERSION = "v3"

DEFAULT_STATUS = "draft"

DEFAULT_ASSESSMENT_MATURITY = "exploratory"

DEFAULT_ALIGNMENT_REFERENCE = "Human-defined alignment objectives"


# =============================================================
# EXCEPTIONS
# =============================================================

class ScenarioGenerationError(RuntimeError):
    """Raised when a scenario generation stage fails."""

    def __init__(
        self,
        stage: str,
        message: str,
    ) -> None:
        super().__init__(message)
        self.stage = stage


# =============================================================
# REQUIRED PARAMETERS
# =============================================================

REQUIRED_PARAMETERS = {
    "initial_origin",
    "development_dynamics",
    "architecture",
    "deployment_topology",
    "substrate",
    "deployment_environment",
    "substrate_resilience",
    "oversight_type",
    "oversight_effectiveness",
    "control_surface",
    "agency_level",
    "agency_level_confidence",
    "autonomy_degree",
    "autonomy_degree_confidence",
    "alignment_score",
    "alignment_score_confidence",
    "phenomenology_proxy_score",
    "stated_goal",
    "mesa_goals",
    "opacity",
    "deceptiveness",
    "goal_stability",
    "impact_domains",
    "deployment_strategy",
}

NUMERIC_PARAMETERS = (
    "agency_level",
    "agency_level_confidence",
    "autonomy_degree",
    "autonomy_degree_confidence",
    "alignment_score",
    "alignment_score_confidence",
    "phenomenology_proxy_score",
    "opacity",
    "deceptiveness",
)

STRING_PARAMETERS = (
    "initial_origin",
    "development_dynamics",
    "architecture",
    "deployment_topology",
    "substrate",
    "deployment_environment",
    "substrate_resilience",
    "oversight_type",
    "oversight_effectiveness",
    "control_surface",
    "stated_goal",
    "goal_stability",
    "deployment_strategy",
)

COLLECTION_PARAMETERS = (
    "mesa_goals",
    "impact_domains",
)


# =============================================================
# PIPELINE STAGE EXECUTION
# =============================================================

def _run_stage(
    stage: str,
    operation: Callable[[], Any],
    scenario_id: str | None = None,
) -> Any:
    """Execute one pipeline stage with structured error handling."""
    try:
        return operation()
    except ScenarioGenerationError:
        raise
    except Exception as exc:
        log.error(
            "scenario.stage.failed",
            stage=stage,
            scenario_id=scenario_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise ScenarioGenerationError(
            stage,
            f"Scenario generation failed during {stage}: {exc}",
        ) from exc


# =============================================================
# PARAMETER VALIDATION
# =============================================================

def _validate_parameters(params: dict[str, Any]) -> None:
    """Validate sampled speculative_mini_v1_1.txt scenario parameters."""
    if not isinstance(params, dict):
        raise ScenarioGenerationError(
            "parameter_validation",
            "Parameter sampler must return a dictionary.",
        )

    missing = REQUIRED_PARAMETERS - params.keys()

    if missing:
        raise ScenarioGenerationError(
            "parameter_validation",
            f"Missing parameters: {sorted(missing)}",
        )

    # ---------------------------------------------------------
    # NUMERIC PARAMETERS
    # ---------------------------------------------------------
    for key in NUMERIC_PARAMETERS:
        value = params[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ScenarioGenerationError(
                "parameter_validation",
                f"Invalid numeric parameter: {key}",
            )

    # ---------------------------------------------------------
    # STRING PARAMETERS
    # ---------------------------------------------------------
    for key in STRING_PARAMETERS:
        value = params[key]
        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            raise ScenarioGenerationError(
                "parameter_validation",
                f"Invalid categorical parameter: {key}",
            )

    # ---------------------------------------------------------
    # COLLECTION PARAMETERS
    # ---------------------------------------------------------
    for key in COLLECTION_PARAMETERS:
        value = params[key]
        if not isinstance(
            value,
            (list, tuple, set),
        ):
            raise ScenarioGenerationError(
                "parameter_validation",
                f"Invalid collection parameter: {key}",
            )

        if key == "impact_domains" and not value:
            raise ScenarioGenerationError(
                "parameter_validation",
                "Impact domains cannot be empty.",
            )

        if any(
            not isinstance(item, str)
            or not item.strip()
            for item in value
        ):
            raise ScenarioGenerationError(
                "parameter_validation",
                f"Invalid collection values: {key}",
            )

        if key == "impact_domains":
            if len(value) != len(set(value)):
                raise ScenarioGenerationError(
                    "parameter_validation",
                    "Impact domains must be unique.",
                )

    log.debug(
        "scenario.parameters.validated",
        parameter_count=len(params),
        mesa_goals_count=len(params["mesa_goals"]),
        impact_domains_count=len(params["impact_domains"]),
    )


# =============================================================
# GENERAL UTILITIES
# =============================================================

def _clamp(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """Keep a numerical value within normalized bounds."""
    return max(
        minimum,
        min(maximum, value),
    )


def _utc_now() -> str:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(
        timezone.utc
    ).isoformat()


# =============================================================
# SCENARIO TITLE
# =============================================================

def _generate_scenario_title(params: dict[str, Any]) -> str:
    """Generate a human-readable scenario title."""
    origin = params["initial_origin"].replace(
        "-",
        " ",
    ).title()

    architecture = params["architecture"].title()
    substrate = params["substrate"].title()

    return (
        f"{origin} {architecture} ASI "
        f"on {substrate} Substrate"
    )


# =============================================================
# TIMELINE CONVERSION
# =============================================================

def _convert_year_range(years: str) -> dict[str, int]:
    """
    Convert legacy timeline year strings into V2 year ranges.

    Supported:
        2040
        2040-2045
        2040-45
        2040+
    """
    if not isinstance(years, str):
        raise ValueError(
            "Timeline years must be a string."
        )

    years = years.strip()

    match = re.fullmatch(
        r"(\d{4})(?:-(\d{2,4})|\+)?",
        years,
    )

    if not match:
        raise ValueError(
            f"Invalid year range: {years}"
        )

    start_year = int(match.group(1))
    end_value = match.group(2)

    result = {
        "start_year": start_year,
    }

    if end_value:
        if len(end_value) == 2:
            end_year = (
                (start_year // 100) * 100
                + int(end_value)
            )
            if end_year < start_year:
                end_year += 100
        else:
            end_year = int(end_value)

        if end_year < start_year:
            raise ValueError(
                f"End year precedes start year: {years}"
            )

        result["end_year"] = end_year

    return result


def _convert_timeline(phases: list[dict]) -> list[dict]:
    """Convert generated timeline phases to V2 format."""
    converted = []

    for phase in phases:
        converted.append({
            "phase": phase["phase"],
            "years": _convert_year_range(
                phase["years"]
            ),
            "description": phase["description"],
            "milestones": phase.get(
                "milestones",
                [],
            ),
        })

    return converted


# =============================================================
# TIMELINE VALIDATION
# =============================================================

def _validate_timeline(timeline: Any) -> None:
    """Validate generated legacy timeline structure."""
    if not isinstance(timeline, list) or not timeline:
        raise ScenarioGenerationError(
            "timeline_validation",
            "Timeline must be a nonempty list.",
        )

    for index, phase in enumerate(timeline):
        if not isinstance(phase, dict):
            raise ScenarioGenerationError(
                "timeline_validation",
                f"Timeline phase {index} must be a dictionary.",
            )

        if not all(
            key in phase
            for key in (
                "phase",
                "years",
                "description",
            )
        ):
            raise ScenarioGenerationError(
                "timeline_validation",
                f"Timeline phase {index} requires "
                "phase, years and description.",
            )

        if (
            not isinstance(phase["phase"], str)
            or len(phase["phase"].strip()) < 2
        ):
            raise ScenarioGenerationError(
                "timeline_validation",
                f"Timeline phase {index} has an invalid name.",
            )

        if (
            not isinstance(phase["years"], str)
            or not phase["years"].strip()
        ):
            raise ScenarioGenerationError(
                "timeline_validation",
                f"Timeline phase {index} has invalid years.",
            )

        if (
            not isinstance(phase["description"], str)
            or len(phase["description"].strip()) < 10
        ):
            raise ScenarioGenerationError(
                "timeline_validation",
                f"Timeline phase {index} has an invalid description.",
            )

        if "milestones" in phase:
            milestones = phase["milestones"]
            if (
                not isinstance(milestones, list)
                or any(
                    not isinstance(item, str)
                    or not item.strip()
                    for item in milestones
                )
            ):
                raise ScenarioGenerationError(
                    "timeline_validation",
                    f"Timeline phase {index} has invalid milestones.",
                )


# =============================================================
# QUANTITATIVE ASSESSMENT
# =============================================================

def _build_quantitative_assessment(
    params: dict[str, Any],
    timeline: list[dict],
) -> dict[str, Any]:
    """
    Build preliminary V2 quantitative assessments.

    IMPORTANT:
        These assessments are heuristic indicators.
        They are not empirically calibrated probabilities
        or statistically validated risk estimates.
    """
    agency = params["agency_level"]
    autonomy = params["autonomy_degree"]
    alignment = params["alignment_score"]
    opacity = params["opacity"]
    deceptiveness = params["deceptiveness"]

    oversight_mapping = {
        "none": 0.0,
        "ineffective": 0.0,
        "partial": 0.5,
        "effective": 1.0,
        "unknown": 0.0,
    }

    oversight = oversight_mapping[
        params["oversight_effectiveness"]
    ]

    # ---------------------------------------------------------
    # PROBABILITY HORIZON
    # ---------------------------------------------------------
    years = [
        phase["years"]
        for phase in timeline
    ]

    probability_horizon = {
        "start_year": min(
            item["start_year"]
            for item in years
        ),
    }

    end_years = [
        item["end_year"]
        for item in years
        if "end_year" in item
    ]

    if end_years:
        probability_horizon["end_year"] = max(
            end_years
        )

    # ---------------------------------------------------------
    # EMERGENCE PROBABILITY HEURISTIC
    # ---------------------------------------------------------
    emergence_probability = _clamp(
        agency * 0.25
        + autonomy * 0.20
        + opacity * 0.15
        + deceptiveness * 0.15
        + (1.0 - alignment) * 0.15
        + (1.0 - oversight) * 0.10
    )

    detection_confidence = _clamp(
        (1.0 - opacity) * 0.6
        + oversight * 0.4
    )

    confidence_values = [
        params["agency_level_confidence"],
        params["autonomy_degree_confidence"],
        params["alignment_score_confidence"],
    ]

    projection_confidence = _clamp(
        sum(confidence_values)
        / len(confidence_values)
    )

    # ---------------------------------------------------------
    # EXISTENTIAL RISK PROXY
    # ---------------------------------------------------------
    existential_risk = _clamp(
        agency * 0.20
        + autonomy * 0.20
        + opacity * 0.15
        + deceptiveness * 0.15
        + (1.0 - alignment) * 0.15
        + (1.0 - oversight) * 0.15
    )

    existential_score = int(
        round(existential_risk * 10)
    )

    # ---------------------------------------------------------
    # RISK ASSESSMENT
    # ---------------------------------------------------------
    categories = [
        "existential",
        "cyber",
        "cognitive",
        "physical",
        "economic",
        "social",
        "political",
    ]

    impact_domains = set(
        params["impact_domains"]
    )

    risk_assessment = {}
    base_weight = 1.0 / len(categories)

    for index, category in enumerate(categories):
        if category == "existential":
            score = existential_score
        else:
            score_value = existential_risk
            if category in impact_domains:
                score_value = min(
                    1.0,
                    score_value * 1.1,
                )
            else:
                score_value *= 0.5

            score = int(
                round(score_value * 10)
            )

        if index < len(categories) - 1:
            category_weight = round(
                base_weight,
                6,
            )
        else:
            category_weight = round(
                1.0 - base_weight * (len(categories) - 1),
                6,
            )

        risk_assessment[category] = {
            "score": score,
            "weight": category_weight,
            "rationale": (
                "Preliminary heuristic estimate derived "
                "from sampled scenario parameters. "
                "Not independently validated."
            ),
            "confidence": projection_confidence,
        }

    return {
        "assessment_metadata": {
            "methodology": (
                "Heuristic parameter-based assessment. "
                "Not empirically calibrated."
            ),
            "methodology_version": "1.0",
            "assessor": "OASIOS speculative_mini_v1_1.txt generator",
            "assessed_at": _utc_now(),
        },
        "probability": {
            "emergence_probability": round(
                emergence_probability,
                4,
            ),
            "emergence_probability_confidence": round(
                projection_confidence,
                4,
            ),
            "probability_horizon": probability_horizon,
            "probability_as_of": date.today().isoformat(),
            "detection_confidence": round(
                detection_confidence,
                4,
            ),
            "projection_confidence": round(
                projection_confidence,
                4,
            ),
            "trend": "undetermined",
            "last_update_reason": (
                "Initial heuristic assessment based on "
                "sampled scenario parameters. "
                "No historical trend data available."
            ),
        },
        "risk_assessment": risk_assessment,
    }


# =============================================================
# SCENARIO CONSTRUCTION
# =============================================================

def _build_scenario(
    scenario_id: str,
    title: str,
    scenario_code: str,
    params: dict[str, Any],
    narrative: str,
    timeline_phases: list[dict],
    model_used: str,
) -> dict[str, Any]:
    """Construct a complete V2.2.0 scenario object."""
    now = _utc_now()

    quantitative_assessment = (
        _build_quantitative_assessment(
            params,
            timeline_phases,
        )
    )

    scenario = {
        # -----------------------------------------------------
        # SCHEMA AND IDENTIFICATION
        # -----------------------------------------------------
        "schema_version": SCHEMA_VERSION,
        "id": scenario_id,
        "title": title,
        "scenario_code": scenario_code,
        "status": DEFAULT_STATUS,
        "related_scenarios": [],

        # -----------------------------------------------------
        # METADATA
        # -----------------------------------------------------
        "metadata": {
            "created": now,
            "last_updated": now,
            "version": 1,
            "source": "generated",
            "generation_method": GENERATION_METHOD,
            "provenance": {
                "model_used": model_used or "unknown",
                "model_version": "unknown",
                "generation_parameters": {
                    "prompt_version": PROMPT_VERSION,
                },
                "validation": {
                    "checker_version": CHECKER_VERSION,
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
                "generator_identity": (
                    "OASIOS speculative_mini_v1_1.txt scenario generator"
                ),
                "generation_context": (
                    "Automated speculative_mini_v1_1.txt ASI foresight "
                    "scenario generation."
                ),
            },
            "revision_history": [],
        },

        # -----------------------------------------------------
        # ORIGIN
        # -----------------------------------------------------
        "origin": {
            "initial_origin": params["initial_origin"],
            "development_dynamics": (
                params["development_dynamics"]
            ),
        },

        # -----------------------------------------------------
        # ARCHITECTURE
        # -----------------------------------------------------
        "architecture": {
            "type": params["architecture"],
            "deployment_topology": (
                params["deployment_topology"]
            ),
        },

        # -----------------------------------------------------
        # SUBSTRATE
        # -----------------------------------------------------
        "substrate": {
            "type": params["substrate"],
            "deployment_environment": (
                params["deployment_environment"]
            ),
            "resilience": params["substrate_resilience"],
        },

        # -----------------------------------------------------
        # OVERSIGHT
        # -----------------------------------------------------
        "oversight_structure": {
            "type": params["oversight_type"],
            "effectiveness": (
                params["oversight_effectiveness"]
            ),
            "control_surface": params["control_surface"],
        },

        # -----------------------------------------------------
        # CORE CAPABILITIES
        # -----------------------------------------------------
        "core_capabilities": {
            "agency_level": params["agency_level"],
            "agency_level_confidence": (
                params["agency_level_confidence"]
            ),
            "autonomy_degree": params["autonomy_degree"],
            "autonomy_degree_confidence": (
                params["autonomy_degree_confidence"]
            ),
            "alignment_score": params["alignment_score"],
            "alignment_score_confidence": (
                params["alignment_score_confidence"]
            ),
            "alignment_reference": params.get(
                "alignment_reference",
                DEFAULT_ALIGNMENT_REFERENCE,
            ),
            "phenomenology_proxy_score": (
                params["phenomenology_proxy_score"]
            ),
            "phenomenology_proxy_confidence": params.get(
                "phenomenology_proxy_confidence",
                0.3,
            ),
            "phenomenology_assessment_basis": params.get(
                "phenomenology_assessment_basis",
                "unknown",
            ),
        },

        # -----------------------------------------------------
        # GOALS AND BEHAVIOR
        # -----------------------------------------------------
        "goals_and_behavior": {
            "stated_goal": params["stated_goal"],
            "mesa_goals": list(params["mesa_goals"]),
            "opacity": params["opacity"],
            "opacity_confidence": params.get(
                "opacity_confidence",
                0.3,
            ),
            "deceptiveness": params["deceptiveness"],
            "deceptiveness_confidence": params.get(
                "deceptiveness_confidence",
                0.3,
            ),
            "goal_stability": params["goal_stability"],
            "goal_stability_confidence": params.get(
                "goal_stability_confidence",
                0.3,
            ),
        },

        # -----------------------------------------------------
        # IMPACT AND CONTROL
        # -----------------------------------------------------
        "impact_and_control": {
            "impact_domains": sorted(
                set(params["impact_domains"])
            ),
            "deployment_strategy": (
                params["deployment_strategy"]
            ),
        },

        # -----------------------------------------------------
        # ASSESSMENT MATURITY
        # -----------------------------------------------------
        "assessment_maturity": (
            DEFAULT_ASSESSMENT_MATURITY
        ),

        # -----------------------------------------------------
        # ASSUMPTIONS
        # -----------------------------------------------------
        "assumptions": [],

        # -----------------------------------------------------
        # CAUSAL MECHANISMS
        # -----------------------------------------------------
        "causal_mechanisms": [],

        # -----------------------------------------------------
        # SCENARIO CONTENT
        # -----------------------------------------------------
        "scenario_content": {
            "title": title,
            "narrative": narrative,
            "timeline": {
                "phases": timeline_phases,
            },
        },

        # -----------------------------------------------------
        # QUANTITATIVE ASSESSMENT
        # -----------------------------------------------------
        "quantitative_assessment": (
            quantitative_assessment
        ),

        # -----------------------------------------------------
        # OBSERVABLE EVIDENCE
        # -----------------------------------------------------
        "observable_evidence": {
            "key_indicators": [],
            "supporting_signals": [],
        },

        # -----------------------------------------------------
        # EXTENSIONS
        # -----------------------------------------------------
        "extensions": {},
    }

    return scenario


# =============================================================
# MAIN SCENARIO GENERATION
# =============================================================

def generate_scenario() -> dict[str, Any] | None:
    """
    Generate, validate and persist one speculative_mini_v1_1.txt scenario.

    Returns:
        Complete scenario dictionary on success.
        None when quality or schema validation rejects it.

    Raises:
        ScenarioGenerationError when an operational stage fails.
    """
    scenario_id = str(uuid.uuid4())

    log.info(
        "scenario.generation.started",
        scenario_id=scenario_id,
        generation_method=GENERATION_METHOD,
        schema_version=SCHEMA_VERSION,
    )

    # =========================================================
    # 1. DATABASE INITIALIZATION
    # =========================================================
    _run_stage(
        "storage_initialization",
        init_db,
        scenario_id,
    )

    # =========================================================
    # 2. PARAMETER SAMPLING
    # =========================================================
    params = _run_stage(
        "parameter_sampling",
        sample_parameters,
        scenario_id,
    )

    _validate_parameters(params)

    log.debug(
        "scenario.parameters.sampled",
        scenario_id=scenario_id,
        count=len(params),
    )

    # =========================================================
    # 3. SCENARIO CODE GENERATION
    # =========================================================
    scenario_code = _run_stage(
        "scenario_code_generation",
        lambda: abbreviate(params),
        scenario_id,
    )

    if (
        not isinstance(scenario_code, str)
        or not re.fullmatch(
            r"[A-Z0-9][A-Z0-9-]{0,49}",
            scenario_code,
        )
    ):
        raise ScenarioGenerationError(
            "scenario_code_generation",
            "Invalid V2 scenario code.",
        )

    # =========================================================
    # 4. HUMAN-READABLE TITLE GENERATION
    # =========================================================
    title = _run_stage(
        "title_generation",
        lambda: _generate_scenario_title(params),
        scenario_id,
    )

    if (
        not isinstance(title, str)
        or not 3 <= len(title) <= 150
    ):
        raise ScenarioGenerationError(
            "title_generation",
            "Invalid scenario title.",
        )

    # =========================================================
    # 5. TIMELINE GENERATION
    # =========================================================
    timeline_phases = _run_stage(
        "timeline_generation",
        lambda: generate_scenario_timeline(
            params=params,
            precursor_density=0.0,
            dominant_tags=[],
        ),
        scenario_id,
    )

    _validate_timeline(timeline_phases)

    log.info(
        "scenario.timeline.generated",
        scenario_id=scenario_id,
        phases=len(timeline_phases),
    )

    # =========================================================
    # 6. NARRATIVE GENERATION
    # =========================================================
    success, narrative, model_used = _run_stage(
        "narrative_generation",
        lambda: generate_narrative(
            title=title,
            params=params,
            timeline=timeline_phases,
        ),
        scenario_id,
    )

    if not success:
        raise ScenarioGenerationError(
            "narrative_generation",
            str(narrative),
        )

    if (
        not isinstance(narrative, str)
        or len(narrative.strip()) < 50
    ):
        log.warning(
            "scenario.narrative_generation.rejected",
            scenario_id=scenario_id,
            reason="invalid_or_short_narrative",
        )
        return None

    # =========================================================
    # 7. NARRATIVE CONSISTENCY VALIDATION
    # =========================================================
    checker = _run_stage(
        "consistency_checker_initialization",
        lambda: NarrativeChecker(
            params=params,
            timeline=timeline_phases,
        ),
        scenario_id,
    )

    consistent, failures = _run_stage(
        "consistency_check",
        lambda: checker.check(narrative),
        scenario_id,
    )

    if not consistent:
        log.warning(
            "scenario.consistency_check.rejected",
            scenario_id=scenario_id,
            failures=failures,
        )
        return None

    # =========================================================
    # 8. TIMELINE CONVERSION
    # =========================================================
    timeline_v2 = _run_stage(
        "timeline_conversion",
        lambda: _convert_timeline(timeline_phases),
        scenario_id,
    )

    # =========================================================
    # 9. SCENARIO CONSTRUCTION
    # =========================================================
    scenario = _run_stage(
        "scenario_construction",
        lambda: _build_scenario(
            scenario_id=scenario_id,
            title=title,
            scenario_code=scenario_code,
            params=params,
            narrative=narrative,
            timeline_phases=timeline_v2,
            model_used=model_used,
        ),
        scenario_id,
    )

    # =========================================================
    # 10. SCHEMA VALIDATION
    # =========================================================
    valid, errors = _run_stage(
        "schema_validation",
        lambda: SchemaManager.validate(scenario),
        scenario_id,
    )

    if not valid:
        scenario["metadata"]["provenance"]["validation"].update({
            "status": "failed",
            "errors": [
                str(error)
                for error in errors
            ],
        })

        log.warning(
            "scenario.schema_validation.rejected",
            scenario_id=scenario_id,
            errors=errors,
        )
        return None

    # =========================================================
    # 11. RECORD VALIDATION SUCCESS
    # =========================================================
    scenario["metadata"]["provenance"]["validation"].update({
        "status": "passed",
        "validated_at": _utc_now(),
    })

    # =========================================================
    # 12. PERSISTENCE
    # =========================================================
    _run_stage(
        "persistence",
        lambda: save_scenario(
            scenario=scenario,
            parameters=params,
            generation_method=GENERATION_METHOD,
        ),
        scenario_id,
    )

    # =========================================================
    # 13. SUCCESS
    # =========================================================
    log.info(
        "scenario.generation.succeeded",
        scenario_id=scenario_id,
        title=title,
        scenario_code=scenario_code,
        model=model_used,
        generation_method=GENERATION_METHOD,
        schema_version=SCHEMA_VERSION,
    )

    return scenario


# =============================================================
# DIRECT EXECUTION
# =============================================================

if __name__ == "__main__":
    try:
        result = generate_scenario()
        if result:
            print("\n======================================")
            print("SPECULATIVE SCENARIO GENERATED")
            print("======================================")
            print("ID:", result["id"])
            print("Title:", result["title"])
            print("Code:", result["scenario_code"])
            print("Schema:", result["schema_version"])
            print("Status:", result["status"])
            print(
                "Method:",
                result["metadata"]["generation_method"],
            )
            print(
                "Timeline phases:",
                len(
                    result["scenario_content"]["timeline"]["phases"]
                ),
            )
            print("\nScenario saved successfully.")
        else:
            print("\nScenario generation was rejected.")
    except ScenarioGenerationError as exc:
        log.error(
            "scenario.generation.failed",
            stage=exc.stage,
            error=str(exc),
        )
        print(
            f"\nGeneration failed at stage: {exc.stage}"
        )
        print(str(exc))