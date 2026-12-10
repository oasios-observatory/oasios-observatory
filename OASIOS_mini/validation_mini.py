"""
OASIOS MINI v1.3.3
Independent Scenario Validation

File:
OASIOS_mini/validation_mini.py

Purpose:
1. Preserve authoritative experimental parameters.
2. Enforce categorical ASI profile.
3. Validate narrative length.
4. Validate analytical completeness.
5. Validate timeline consistency.
6. Validate impact-domain coverage.
7. Perform JSON Schema validation.
"""

import json
from typing import Any, Dict, List, Optional


MIN_NARRATIVE_WORDS = 500
MAX_NARRATIVE_WORDS = 700

REQUIRED_CAUSAL_MECHANISMS = 3
REQUIRED_TIMELINE_EVENTS = 2
REQUIRED_HUMAN_RESPONSES = 1
REQUIRED_FEEDBACK_LOOPS = 1
REQUIRED_ASSUMPTIONS = 2
REQUIRED_UNCERTAINTIES = 2


class ScenarioValidationError(Exception):
    """Raised when a generated scenario fails validation."""


def word_count(text: str) -> int:
    """Return the number of whitespace-separated words."""

    if not isinstance(text, str):
        return 0

    return len(text.split())


def validate_narrative(
    scenario: Dict[str, Any],
    minimum: int = MIN_NARRATIVE_WORDS,
    maximum: int = MAX_NARRATIVE_WORDS
) -> List[str]:

    errors = []

    pathway = scenario.get("development_pathway", {})

    narrative = pathway.get("narrative", "")

    if not isinstance(narrative, str):
        return ["Narrative must be a string."]

    count = word_count(narrative)

    if count < minimum:
        errors.append(
            f"Narrative contains {count} words; "
            f"minimum required is {minimum}."
        )

    if count > maximum:
        errors.append(
            f"Narrative contains {count} words; "
            f"maximum permitted is {maximum}."
        )

    return errors


def validate_categorical_profile(
    scenario: Dict[str, Any],
    required_profile: Dict[str, Any]
) -> List[str]:

    errors = []

    profile = scenario.get("asi_profile", {})

    categorical_fields = [
        "origin",
        "architecture",
        "autonomy",
        "alignment",
        "oversight",
        "goals"
    ]

    for field in categorical_fields:

        expected = required_profile.get(field)

        actual = profile.get(field)

        if actual != expected:

            errors.append(
                f"ASI profile mismatch: {field}. "
                f"Expected '{expected}', received '{actual}'."
            )

    return errors


def validate_parameter_profile(
    scenario: Dict[str, Any],
    parameters: Dict[str, Any]
) -> List[str]:

    errors = []

    actual = scenario.get("parameter_profile", {})

    if not isinstance(actual, dict):
        return ["parameter_profile must be an object."]

    for field, expected in parameters.items():

        received = actual.get(field)

        if received != expected:

            errors.append(
                f"Experimental parameter mismatch: {field}. "
                f"Expected '{expected}', received '{received}'."
            )

    return errors


def validate_scenario_type(
    scenario: Dict[str, Any]
) -> List[str]:

    if scenario.get("scenario_type") != "speculative":

        return [
            "scenario_type must be exactly 'speculative'."
        ]

    return []


def validate_impacts(
    scenario: Dict[str, Any],
    parameters: Dict[str, Any]
) -> List[str]:

    errors = []

    required_domains = set(
        parameters.get("impact_domains", [])
    )

    impacts = scenario.get("impacts", [])

    if not isinstance(impacts, list):

        return ["impacts must be an array."]

    actual_domains = set()

    for impact in impacts:

        if not isinstance(impact, dict):
            errors.append("Every impact must be an object.")
            continue

        domain = impact.get("domain")

        if domain:
            actual_domains.add(domain)

    missing = required_domains - actual_domains

    unexpected = actual_domains - required_domains

    for domain in sorted(missing):

        errors.append(
            f"Missing required impact domain: {domain}."
        )

    for domain in sorted(unexpected):

        errors.append(
            f"Unexpected impact domain: {domain}."
        )

    return errors


def validate_timeline(
    scenario: Dict[str, Any]
) -> List[str]:

    errors = []

    pathway = scenario.get("development_pathway", {})

    timeline = pathway.get("timeline", [])

    if not isinstance(timeline, list):

        return ["timeline must be an array."]

    if len(timeline) < REQUIRED_TIMELINE_EVENTS:

        errors.append(
            f"Timeline contains {len(timeline)} events; "
            f"minimum required is {REQUIRED_TIMELINE_EVENTS}."
        )

        return errors

    years = []

    for index, event in enumerate(timeline):

        if not isinstance(event, dict):

            errors.append(
                f"Timeline event {index} must be an object."
            )

            continue

        year = event.get("year")

        if not isinstance(year, int):

            errors.append(
                f"Timeline event {index} has an invalid year."
            )

            continue

        years.append(year)

    if years != sorted(years):

        errors.append(
            "Timeline events must be chronologically ordered."
        )

    return errors


def validate_analytical_completeness(
    scenario: Dict[str, Any]
) -> List[str]:

    errors = []

    pathway = scenario.get("development_pathway", {})

    if not isinstance(pathway, dict):

        return ["development_pathway must be an object."]

    checks = [
        (
            "causal_mechanisms",
            REQUIRED_CAUSAL_MECHANISMS
        ),
        (
            "human_strategic_responses",
            REQUIRED_HUMAN_RESPONSES
        ),
        (
            "feedback_loops",
            REQUIRED_FEEDBACK_LOOPS
        ),
        (
            "uncertainties",
            REQUIRED_UNCERTAINTIES
        )
    ]

    for field, minimum in checks:

        value = pathway.get(field, [])

        if not isinstance(value, list):

            errors.append(
                f"{field} must be an array."
            )

        elif len(value) < minimum:

            errors.append(
                f"{field} contains {len(value)} items; "
                f"minimum required is {minimum}."
            )

    assumptions = scenario.get("assumptions", [])

    if not isinstance(assumptions, list):

        errors.append("assumptions must be an array.")

    elif len(assumptions) < REQUIRED_ASSUMPTIONS:

        errors.append(
            f"assumptions contains {len(assumptions)} items; "
            f"minimum required is {REQUIRED_ASSUMPTIONS}."
        )

    return errors


def validate_turning_point(
    scenario: Dict[str, Any]
) -> List[str]:

    errors = []

    pathway = scenario.get("development_pathway", {})

    turning_point = pathway.get("turning_point")

    if not isinstance(turning_point, str):

        errors.append("turning_point must be a string.")

    elif len(turning_point.strip()) < 20:

        errors.append(
            "turning_point must contain at least 20 characters."
        )

    alternative = pathway.get("alternative_pathway", {})

    required_fields = [
        "trigger_condition",
        "actors",
        "development",
        "outcome"
    ]

    if not isinstance(alternative, dict):

        return errors + [
            "alternative_pathway must be an object."
        ]

    for field in required_fields:

        value = alternative.get(field)

        if not isinstance(value, str) or len(value.strip()) < 10:

            errors.append(
                f"alternative_pathway.{field} is missing "
                "or insufficiently detailed."
            )

    return errors


def validate_json_schema(
    scenario: Dict[str, Any],
    schema: Dict[str, Any]
) -> List[str]:

    try:

        from jsonschema import Draft7Validator, FormatChecker

    except ImportError:

        return [
            "jsonschema is not installed. "
            "Install it using: pip install jsonschema"
        ]

    validator = Draft7Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    for error in validator.iter_errors(scenario):

        path = ".".join(str(part) for part in error.absolute_path)

        if not path:
            path = "root"

        errors.append(
            f"{path}: {error.message}"
        )

    return errors


def apply_authoritative_fields(
    scenario: Dict[str, Any],
    parameters: Dict[str, Any],
    required_profile: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Apply generator-owned experimental configuration.

    This should be called after JSON parsing and before
    semantic and schema validation.

    The LLM is not permitted to redefine these values.
    """

    scenario["scenario_type"] = "speculative"

    scenario["parameter_profile"] = dict(parameters)

    generated_profile = scenario.get("asi_profile", {})

    if not isinstance(generated_profile, dict):
        generated_profile = {}

    generated_capabilities = generated_profile.get(
        "capabilities", []
    )

    generated_characterization = generated_profile.get(
        "asi_characterization", ""
    )

    generated_profile.update({
        "origin": required_profile["origin"],
        "architecture": required_profile["architecture"],
        "autonomy": required_profile["autonomy"],
        "alignment": required_profile["alignment"],
        "oversight": required_profile["oversight"],
        "goals": required_profile["goals"],
        "capabilities": generated_capabilities,
        "asi_characterization": generated_characterization
    })

    scenario["asi_profile"] = generated_profile

    return scenario


def validate_scenario(
    scenario: Dict[str, Any],
    parameters: Dict[str, Any],
    required_profile: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None
) -> List[str]:
    """
    Run all independent validation checks.

    Returns an empty list when every check passes.
    """

    errors = []

    errors.extend(
        validate_scenario_type(scenario)
    )

    errors.extend(
        validate_categorical_profile(
            scenario,
            required_profile
        )
    )

    errors.extend(
        validate_parameter_profile(
            scenario,
            parameters
        )
    )

    errors.extend(
        validate_narrative(scenario)
    )

    errors.extend(
        validate_impacts(
            scenario,
            parameters
        )
    )

    errors.extend(
        validate_timeline(scenario)
    )

    errors.extend(
        validate_analytical_completeness(scenario)
    )

    errors.extend(
        validate_turning_point(scenario)
    )

    if schema is not None:

        errors.extend(
            validate_json_schema(
                scenario,
                schema
            )
        )

    return errors


def print_validation_report(
    errors: List[str]
) -> bool:

    print("\n" + "=" * 65)
    print("OASIOS MINI — VALIDATION REPORT")
    print("=" * 65)

    if not errors:

        print("STRUCTURAL VALIDATION: PASSED")
        print("PARAMETER VALIDATION: PASSED")
        print("SEMANTIC VALIDATION: PASSED")
        print("NARRATIVE VALIDATION: PASSED")

        print("\nSCENARIO ACCEPTED.")

        print("=" * 65)

        return True

    print(f"VALIDATION FAILED: {len(errors)} error(s)\n")

    for index, error in enumerate(errors, 1):

        print(f"{index}. {error}")

    print("\nSCENARIO REJECTED.")

    print("=" * 65)

    return False
