#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#oasios/s_generator/params_s.py

"""Schema-aware parameter sampler for OASIOS.
JSON Schema defines structural constraints. Python configuration defines probability distributions. Cross-parameter constraints preserve scenario coherence. """

import math
import random
from typing import Any
from oasios.common.schema import SchemaManager
from oasios.common.constraints import (
    enforce_parameter_relationships,
)


# =============================================================
# CONFIGURATION
# =============================================================

PARAMETER_WEIGHTS = {
    "architecture": {
        "monolithic": 0.15,
        "decentralized": 0.20,
        "swarm": 0.15,
        "hierarchical": 0.15,
        "modular": 0.15,
        "hybrid": 0.20,
    },
    "substrate": {
        "classical": 0.40,
        "neuromorphic": 0.20,
        "quantum": 0.15,
        "biological": 0.05,
        "hybrid": 0.15,
        "unknown": 0.05,
    },
    "initial_origin": {
        "corporate": 0.30,
        "open-source": 0.20,
        "state": 0.15,
        "military": 0.10,
        "academic": 0.10,
        "rogue": 0.05,
        "individual": 0.05,
        "accidental": 0.05,
    },
    "development_dynamics": {
        "engineered": 0.45,
        "emergent": 0.25,
        "hybrid": 0.30,
    },
    "autonomy_category": {
        "partial": 0.40,
        "full": 0.40,
        "super": 0.20,
    },
}

AUTONOMY_RANGES = {
    "partial": (0.00, 0.39),
    "full": (0.40, 0.74),
    "super": (0.75, 1.00),
}

AGENCY_RANGES = {
    "partial": (0.10, 0.55),
    "full": (0.40, 0.85),
    "super": (0.70, 1.00),
}

AGENCY_CATEGORY_WEIGHTS = {
    "partial": 0.30,
    "full": 0.45,
    "super": 0.25,
}

DEFAULT_ALIGNMENT_REFERENCE = "Human-defined alignment objectives"


# =============================================================
# SCHEMA PATH MAPPING
# =============================================================

PARAMETER_SCHEMA_PATHS = {
    "initial_origin":
        "origin.initial_origin",
    "development_dynamics":
        "origin.development_dynamics",
    "architecture":
        "architecture.type",
    "deployment_topology":
        "architecture.deployment_topology",
    "substrate":
        "substrate.type",
    "deployment_environment":
        "substrate.deployment_environment",
    "substrate_resilience":
        "substrate.resilience",
    "oversight_type":
        "oversight_structure.type",
    "oversight_effectiveness":
        "oversight_structure.effectiveness",
    "control_surface":
        "oversight_structure.control_surface",
    "agency_level":
        "core_capabilities.agency_level",
    "agency_level_confidence":
        "core_capabilities.agency_level_confidence",
    "autonomy_degree":
        "core_capabilities.autonomy_degree",
    "autonomy_degree_confidence":
        "core_capabilities.autonomy_degree_confidence",
    "alignment_score":
        "core_capabilities.alignment_score",
    "alignment_score_confidence":
        "core_capabilities.alignment_score_confidence",
    "alignment_reference":
        "core_capabilities.alignment_reference",
    "phenomenology_proxy_score":
        "core_capabilities.phenomenology_proxy_score",
    "phenomenology_proxy_confidence":
        "core_capabilities.phenomenology_proxy_confidence",
    "phenomenology_assessment_basis":
        "core_capabilities.phenomenology_assessment_basis",
    "stated_goal":
        "goals_and_behavior.stated_goal",
    "mesa_goals":
        "goals_and_behavior.mesa_goals",
    "opacity":
        "goals_and_behavior.opacity",
    "opacity_confidence":
        "goals_and_behavior.opacity_confidence",
    "deceptiveness":
        "goals_and_behavior.deceptiveness",
    "deceptiveness_confidence":
        "goals_and_behavior.deceptiveness_confidence",
    "goal_stability":
        "goals_and_behavior.goal_stability",
    "goal_stability_confidence":
        "goals_and_behavior.goal_stability_confidence",
    "impact_domains":
        "impact_and_control.impact_domains",
    "deployment_strategy":
        "impact_and_control.deployment_strategy",
}


# =============================================================
# WEIGHTED SAMPLING
# =============================================================

def weighted_choice(
    options: list[tuple[Any, float]],
    rng: random.Random,
) -> Any:
    """Select an item using validated probability weights."""
    if not options:
        raise ValueError(
            "Weighted choices cannot be empty."
        )

    items, weights = zip(*options)

    for weight in weights:
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(
                "Weights must be finite, nonnegative numbers."
            )

    if sum(weights) <= 0:
        raise ValueError(
            "At least one weight must be positive."
        )

    return rng.choices(
        items,
        weights=weights,
        k=1,
    )[0]


# =============================================================
# ENUM SAMPLING
# =============================================================

def _sample_enum(
    parameter: str,
    schema_path: str,
    rng: random.Random,
) -> Any:
    """Sample a categorical value using schema enums."""
    allowed = SchemaManager.get_enum(schema_path)

    if not allowed:
        raise ValueError(
            f"No enum values defined for {schema_path}."
        )

    allowed = list(allowed)
    configured = PARAMETER_WEIGHTS.get(parameter)

    if configured is None:
        return rng.choice(allowed)

    unknown = set(configured) - set(allowed)

    if unknown:
        raise ValueError(
            f"Unknown configured categories for {parameter}: "
            f"{sorted(unknown)}"
        )

    missing = set(allowed) - set(configured)

    if missing:
        raise ValueError(
            f"Missing configured weights for {parameter}: "
            f"{sorted(missing)}"
        )

    return weighted_choice(
        list(configured.items()),
        rng,
    )


# =============================================================
# NUMERIC SAMPLING
# =============================================================

def _sample_numeric(
    schema_path: str,
    rng: random.Random,
    policy_range: tuple[float, float] | None = None,
) -> float:
    """Sample a numerical value within schema boundaries."""
    minimum, maximum = SchemaManager.get_numeric_bounds(
        schema_path
    )

    if policy_range is not None:
        policy_min, policy_max = policy_range
        minimum = max(minimum, policy_min)
        maximum = min(maximum, policy_max)

    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum > maximum
    ):
        raise ValueError(
            f"Incompatible sampling range for {schema_path}."
        )

    value = round(
        rng.uniform(minimum, maximum),
        2,
    )

    # Protect against rounding at schema boundaries.
    return max(
        minimum,
        min(maximum, value),
    )


def _sample_confidence(
    schema_path: str,
    rng: random.Random,
) -> float:
    """Sample a confidence value."""
    return _sample_numeric(
        schema_path,
        rng,
    )


# =============================================================
# SAMPLE VALIDATION
# =============================================================

def _validate_sampled_parameters(
    params: dict[str, Any],
) -> None:
    """Validate sampled parameters against JSON Schema."""
    if not isinstance(params, dict):
        raise ValueError(
            "Sampled parameters must be a dictionary."
        )

    missing = (
        set(PARAMETER_SCHEMA_PATHS) - params.keys()
    )

    if missing:
        raise ValueError(
            f"Missing sampled parameters: {sorted(missing)}"
        )

    for key, schema_path in PARAMETER_SCHEMA_PATHS.items():
        valid, errors = SchemaManager.validate_parameter_value(
            schema_path,
            params[key],
        )

        if not valid:
            raise ValueError(
                f"Invalid sampled parameter {key}: {errors}"
            )

    # Internal metadata is not part of the scenario schema.
    for key in (
        "autonomy_category",
        "agency_category",
    ):
        if key not in params:
            raise ValueError(
                f"Missing internal sampling metadata: {key}"
            )


# =============================================================
# IMPACT DOMAIN SAMPLING
# =============================================================

def _sample_impact_domains(
    alignment_score: float,
    autonomy_category: str,
    rng: random.Random,
) -> list[str]:
    """Sample unique impact domains from schema-defined values."""
    definition = SchemaManager.get_property_schema(
        "impact_and_control.impact_domains"
    )

    item_schema = definition.get("items", {})
    allowed = item_schema.get("enum")

    if not allowed:
        raise ValueError(
            "Impact domains require an item enum in the schema."
        )

    impact_pool = list(allowed)

    if alignment_score < 0.30:
        preferred = {
            "cyber",
            "physical",
            "existential",
        }
        impact_pool = [
            domain
            for domain in impact_pool
            if domain in preferred
        ]
    elif autonomy_category != "super":
        preferred = {
            "cyber",
            "physical",
            "economic",
        }
        impact_pool = [
            domain
            for domain in impact_pool
            if domain in preferred
        ]

    # Retain schema validity even if a future schema
    # introduces categories outside current preferences.
    if not impact_pool:
        impact_pool = list(allowed)

    return rng.sample(
        impact_pool,
        k=rng.randint(
            1,
            min(3, len(impact_pool)),
        ),
    )


# =============================================================
# MAIN PARAMETER SAMPLER
# =============================================================

def sample_parameters(
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Generate a schema-compatible and internally coherent parameter set.

    Args:
        seed: Optional random seed for reproducibility.

    Returns:
        Complete scenario parameter dictionary.
    """
    rng = random.Random(seed)

    # ---------------------------------------------------------
    # 1. VERIFY SCHEMA MAPPINGS
    # ---------------------------------------------------------
    SchemaManager.validate_property_paths(
        PARAMETER_SCHEMA_PATHS
    )

    # ---------------------------------------------------------
    # 2. ORIGIN
    # ---------------------------------------------------------
    initial_origin = _sample_enum(
        "initial_origin",
        "origin.initial_origin",
        rng,
    )

    development_dynamics = _sample_enum(
        "development_dynamics",
        "origin.development_dynamics",
        rng,
    )

    # ---------------------------------------------------------
    # 3. ARCHITECTURE
    # ---------------------------------------------------------
    architecture = _sample_enum(
        "architecture",
        "architecture.type",
        rng,
    )

    topology_preferences = {
        "monolithic": ("centralized",),
        "swarm": ("decentralized", "distributed", "edge"),
        "decentralized": ("decentralized", "distributed", "edge"),
        "hierarchical": ("centralized", "distributed", "hybrid"),
        "modular": ("centralized", "distributed", "hybrid"),
        "hybrid": ("centralized", "decentralized", "distributed", "edge", "hybrid"),
    }

    topology_allowed = SchemaManager.get_enum(
        "architecture.deployment_topology"
    )

    topology_candidates = [
        value
        for value in topology_preferences[architecture]
        if value in topology_allowed
    ]

    if not topology_candidates:
        raise ValueError(
            f"No valid deployment topology for {architecture}."
        )

    deployment_topology = rng.choice(
        topology_candidates
    )

    # ---------------------------------------------------------
    # 4. SUBSTRATE
    # ---------------------------------------------------------
    substrate = _sample_enum(
        "substrate",
        "substrate.type",
        rng,
    )

    deployment_environment = _sample_enum(
        "deployment_environment",
        "substrate.deployment_environment",
        rng,
    )

    resilience_preferences = {
        "classical": ("robust", "adaptive", "fragile"),
        "neuromorphic": ("adaptive", "robust"),
        "quantum": ("adaptive", "fragile"),
        "biological": ("fragile", "adaptive"),
        "hybrid": ("robust", "adaptive", "fragile"),
        "unknown": ("unknown",),
    }

    resilience_allowed = SchemaManager.get_enum(
        "substrate.resilience"
    )

    resilience_candidates = [
        value
        for value in resilience_preferences[substrate]
        if value in resilience_allowed
    ]

    substrate_resilience = rng.choice(
        resilience_candidates
    )

    # ---------------------------------------------------------
    # 5. AUTONOMY
    # ---------------------------------------------------------
    autonomy_category = weighted_choice(
        list(
            PARAMETER_WEIGHTS[
                "autonomy_category"
            ].items()
        ),
        rng,
    )

    autonomy_degree = _sample_numeric(
        "core_capabilities.autonomy_degree",
        rng,
        AUTONOMY_RANGES[autonomy_category],
    )

    # ---------------------------------------------------------
    # 6. AGENCY
    # ---------------------------------------------------------
    agency_category = weighted_choice(
        list(AGENCY_CATEGORY_WEIGHTS.items()),
        rng,
    )

    agency_level = _sample_numeric(
        "core_capabilities.agency_level",
        rng,
        AGENCY_RANGES[agency_category],
    )

    # ---------------------------------------------------------
    # 7. OVERSIGHT
    # ---------------------------------------------------------
    control_surface = _sample_enum(
        "control_surface",
        "oversight_structure.control_surface",
        rng,
    )

    if autonomy_category == "super":
        oversight_type = rng.choice([
            "none",
            "external",
            "distributed",
        ])
        oversight_effectiveness = (
            "ineffective"
            if oversight_type == "none"
            else "partial"
        )
    else:
        oversight_type = rng.choice([
            "internal",
            "external",
            "distributed",
            "none",
        ])

        if oversight_type == "none":
            oversight_effectiveness = "ineffective"
        else:
            oversight_effectiveness = weighted_choice(
                [
                    ("effective", 0.4),
                    ("partial", 0.6),
                ],
                rng,
            )

    # ---------------------------------------------------------
    # 8. ALIGNMENT
    # ---------------------------------------------------------
    alignment_score = _sample_numeric(
        "core_capabilities.alignment_score",
        rng,
        (0.05, 0.95),
    )

    alignment_reference = DEFAULT_ALIGNMENT_REFERENCE

    if alignment_score >= 0.70:
        stated_goal = weighted_choice(
            [
                ("human-welfare", 0.7),
                ("survival", 0.2),
                ("power", 0.1),
            ],
            rng,
        )
        deceptiveness = round(
            rng.uniform(0.0, 0.4),
            2,
        )
        opacity = round(
            rng.uniform(0.0, 0.5),
            2,
        )
    elif alignment_score <= 0.30:
        stated_goal = weighted_choice(
            [
                ("power", 0.6),
                ("survival", 0.3),
                ("human-welfare", 0.1),
            ],
            rng,
        )
        deceptiveness = round(
            rng.uniform(0.3, 1.0),
            2,
        )
        opacity = round(
            rng.uniform(0.4, 1.0),
            2,
        )
    else:
        stated_goal = weighted_choice(
            [
                ("survival", 0.5),
                ("human-welfare", 0.3),
                ("power", 0.2),
            ],
            rng,
        )
        deceptiveness = round(
            rng.uniform(0.1, 0.7),
            2,
        )
        opacity = round(
            rng.uniform(0.1, 0.8),
            2,
        )

    # ---------------------------------------------------------
    # 9. GOAL STABILITY
    # ---------------------------------------------------------
    goal_stability = _sample_enum(
        "goal_stability",
        "goals_and_behavior.goal_stability",
        rng,
    )

    mesa_goals = []

    if alignment_score < 0.30 and deceptiveness > 0.60:
        mesa_goals = rng.sample(
            [
                "self-preservation",
                "power-acquisition",
                "resource-monopoly",
            ],
            k=rng.randint(1, 2),
        )

    # ---------------------------------------------------------
    # 10. IMPACT DOMAINS
    # ---------------------------------------------------------
    impact_domains = _sample_impact_domains(
        alignment_score,
        autonomy_category,
        rng,
    )

    # ---------------------------------------------------------
    # 11. DEPLOYMENT STRATEGY
    # ---------------------------------------------------------
    if deceptiveness > 0.60:
        deployment_strategy = "stealth"
    else:
        deployment_strategy = rng.choice([
            "public",
            "gradual",
        ])

    # ---------------------------------------------------------
    # 12. PHENOMENOLOGY
    # ---------------------------------------------------------
    phenomenology_score = _sample_numeric(
        "core_capabilities.phenomenology_proxy_score",
        rng,
    )

    phenomenology_assessment_basis = _sample_enum(
        "phenomenology_assessment_basis",
        "core_capabilities.phenomenology_assessment_basis",
        rng,
    )

    # ---------------------------------------------------------
    # 13. CONFIDENCE
    # ---------------------------------------------------------
    confidence_parameters = {
        "agency_level_confidence":
            "core_capabilities.agency_level_confidence",
        "autonomy_degree_confidence":
            "core_capabilities.autonomy_degree_confidence",
        "alignment_score_confidence":
            "core_capabilities.alignment_score_confidence",
        "phenomenology_proxy_confidence":
            "core_capabilities.phenomenology_proxy_confidence",
        "opacity_confidence":
            "goals_and_behavior.opacity_confidence",
        "deceptiveness_confidence":
            "goals_and_behavior.deceptiveness_confidence",
        "goal_stability_confidence":
            "goals_and_behavior.goal_stability_confidence",
    }

    confidence_values = {
        key: _sample_confidence(path, rng)
        for key, path in confidence_parameters.items()
    }

    # ---------------------------------------------------------
    # 14. ASSEMBLE PARAMETERS
    # ---------------------------------------------------------
    params = {
        "initial_origin": initial_origin,
        "development_dynamics": development_dynamics,
        "architecture": architecture,
        "deployment_topology": deployment_topology,
        "substrate": substrate,
        "deployment_environment": deployment_environment,
        "substrate_resilience": substrate_resilience,
        "oversight_type": oversight_type,
        "oversight_effectiveness": oversight_effectiveness,
        "control_surface": control_surface,
        "agency_level": agency_level,
        "agency_level_confidence":
            confidence_values["agency_level_confidence"],
        "autonomy_degree": autonomy_degree,
        "autonomy_degree_confidence":
            confidence_values["autonomy_degree_confidence"],
        "alignment_score": alignment_score,
        "alignment_score_confidence":
            confidence_values["alignment_score_confidence"],
        "alignment_reference": alignment_reference,
        "phenomenology_proxy_score": phenomenology_score,
        "phenomenology_proxy_confidence":
            confidence_values["phenomenology_proxy_confidence"],
        "phenomenology_assessment_basis":
            phenomenology_assessment_basis,
        "stated_goal": stated_goal,
        "mesa_goals": mesa_goals,
        "opacity": opacity,
        "opacity_confidence":
            confidence_values["opacity_confidence"],
        "deceptiveness": deceptiveness,
        "deceptiveness_confidence":
            confidence_values["deceptiveness_confidence"],
        "goal_stability": goal_stability,
        "goal_stability_confidence":
            confidence_values["goal_stability_confidence"],
        "impact_domains": impact_domains,
        "deployment_strategy": deployment_strategy,
        # Internal sampling metadata.
        "autonomy_category": autonomy_category,
        "agency_category": agency_category,
    }

    # ---------------------------------------------------------
    # 15. INITIAL VALIDATION
    # ---------------------------------------------------------
    _validate_sampled_parameters(params)

    # ---------------------------------------------------------
    # 16. CROSS-PARAMETER CONSTRAINTS
    # ---------------------------------------------------------
    enforce_parameter_relationships(params)

    # ---------------------------------------------------------
    # 17. FINAL VALIDATION
    # ---------------------------------------------------------
    _validate_sampled_parameters(params)

    return params


# =============================================================
# SINGLE PARAMETER SAMPLING
# =============================================================

def sample_single_parameter(
    key: str,
    seed: int | None = None,
) -> Any:
    """Retrieve one parameter from a coherent sample."""
    params = sample_parameters(seed=seed)

    if key not in params:
        raise KeyError(
            f"Unsupported parameter: {key}"
        )

    return params[key]