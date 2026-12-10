#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/common/constraints.py

"""Cross-parameter consistency constraints for OASIOS."""

import math

from typing import Any


class ParameterConstraintError(ValueError):
    """Raised when sampled parameters are internally inconsistent."""


NUMERIC_PARAMETERS = (
    "agency_level",
    "autonomy_degree",
    "alignment_score",
    "opacity",
    "deceptiveness",
)

CONFIDENCE_PARAMETERS = (
    "agency_level_confidence",
    "autonomy_degree_confidence",
    "alignment_score_confidence",
    "phenomenology_proxy_confidence",
    "opacity_confidence",
    "deceptiveness_confidence",
    "goal_stability_confidence",
)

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


def _validate_normalized_value(
    params: dict[str, Any],
    key: str,
    category: str,
) -> None:
    """Validate a finite normalized numerical value."""

    value = params.get(key)

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ParameterConstraintError(
            f"Invalid {category} parameter: {key}. "
            "Expected a finite number between 0 and 1."
        )


def _normalize_category(value: Any) -> str:
    """Normalize categorical values."""

    if not isinstance(value, str):
        return ""

    return (
        value.strip()
        .lower()
        .replace("_", "-")
        .replace(" ", "-")
    )


def _validate_category_range(
    params: dict[str, Any],
    category_key: str,
    numeric_key: str,
    ranges: dict[str, tuple[float, float]],
) -> None:
    """Validate a numerical value against its assigned category."""

    category = _normalize_category(
        params.get(category_key)
    )

    if category not in ranges:
        raise ParameterConstraintError(
            f"Invalid {category_key}: "
            f"{params.get(category_key)!r}."
        )

    value = params[numeric_key]

    lower, upper = ranges[category]

    if not lower <= value <= upper:
        raise ParameterConstraintError(
            f"{numeric_key}={value} does not match "
            f"{category_key}={category!r}. "
            f"Expected range: [{lower}, {upper}]."
        )


def enforce_parameter_relationships(
    params: dict[str, Any],
) -> None:
    """
    Validate cross-parameter relationships.

    This function does not modify sampled quantitative values.

    JSON Schema handles structural validation.
    This module handles semantic consistency.
    """

    if not isinstance(params, dict):
        raise ParameterConstraintError(
            "Parameters must be a dictionary."
        )

    # ---------------------------------------------------------
    # NUMERIC RELATIONSHIPS
    # ---------------------------------------------------------

    for key in NUMERIC_PARAMETERS:
        _validate_normalized_value(
            params,
            key,
            "numeric",
        )

    # ---------------------------------------------------------
    # CONFIDENCE RELATIONSHIPS
    # ---------------------------------------------------------

    for key in CONFIDENCE_PARAMETERS:
        _validate_normalized_value(
            params,
            key,
            "confidence",
        )

    # ---------------------------------------------------------
    # OVERSIGHT CONSISTENCY
    # ---------------------------------------------------------

    oversight_type = _normalize_category(
        params.get("oversight_type")
    )

    oversight_effectiveness = _normalize_category(
        params.get("oversight_effectiveness")
    )

    if not oversight_type:
        raise ParameterConstraintError(
            "Oversight type must be specified."
        )

    if not oversight_effectiveness:
        raise ParameterConstraintError(
            "Oversight effectiveness must be specified."
        )

    if (
        oversight_type == "none"
        and oversight_effectiveness != "ineffective"
    ):
        raise ParameterConstraintError(
            "An oversight structure of type 'none' "
            "cannot have effective oversight."
        )

    # ---------------------------------------------------------
    # AUTONOMY CATEGORY CONSISTENCY
    # ---------------------------------------------------------

    _validate_category_range(
        params,
        "autonomy_category",
        "autonomy_degree",
        AUTONOMY_RANGES,
    )

    # ---------------------------------------------------------
    # AGENCY CATEGORY CONSISTENCY
    # ---------------------------------------------------------

    _validate_category_range(
        params,
        "agency_category",
        "agency_level",
        AGENCY_RANGES,
    )

    # ---------------------------------------------------------
    # IMPACT DOMAIN CONSISTENCY
    # ---------------------------------------------------------

    impact_domains = params.get("impact_domains")

    if (
        not isinstance(impact_domains, list)
        or not impact_domains
    ):
        raise ParameterConstraintError(
            "Impact domains must be a nonempty list."
        )

    if any(
        not isinstance(domain, str)
        or not domain.strip()
        for domain in impact_domains
    ):
        raise ParameterConstraintError(
            "Impact domains must contain nonempty strings."
        )

    normalized_domains = [
        domain.strip().casefold()
        for domain in impact_domains
    ]

    if len(normalized_domains) != len(set(normalized_domains)):
        raise ParameterConstraintError(
            "Impact domains must contain unique values."
        )

    # ---------------------------------------------------------
    # MESA-GOAL CONSISTENCY
    # ---------------------------------------------------------

    mesa_goals = params.get("mesa_goals")

    if (
        not isinstance(mesa_goals, list)
        or any(
            not isinstance(goal, str)
            or not goal.strip()
            for goal in mesa_goals
        )
    ):
        raise ParameterConstraintError(
            "Mesa goals must contain nonempty strings."
        )

    # ---------------------------------------------------------
    # DEPLOYMENT CONSISTENCY
    # ---------------------------------------------------------

    deployment_environment = params.get(
        "deployment_environment"
    )

    if (
        not isinstance(deployment_environment, str)
        or not deployment_environment.strip()
    ):
        raise ParameterConstraintError(
            "Deployment environment must be specified."
        )
