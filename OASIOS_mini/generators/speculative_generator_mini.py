#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OASIOS MINI v1.3.2
Parameter-Preserving ASI Scenario Generator
Live Streaming Edition

Features:
    1. External parameter configuration.
    2. JSON Schema synchronization.
    3. Randomized experimental parameters.
    4. ASI profile mapping.
    5. Ollama live streaming.
    6. Real-time scenario display.
    7. Robust NDJSON parsing.
    8. JSON structural validation.
    9. Parameter consistency validation.
   10. Narrative validation.
   11. ASI characterization validation.
   12. Causal mechanism validation.
   13. Temporal consistency validation.
   14. Impact consistency validation.
   15. Human strategic response validation.
   16. Feedback loop validation.
   17. Alternative pathway validation.
   18. Assumption validation.
   19. Uncertainty validation.
   20. Automatic correction attempts.
   21. SQLite persistence.

Requirements:
    pip install jsonschema

Ollama must be running locally.

Usage:
    python speculative_generator_mini.py
    python speculative_generator_mini.py --count 5
    python speculative_generator_mini.py --count 10 --model qwen3:4b
    python speculative_generator_mini.py --seed 42
    python speculative_generator_mini.py --temperature 0.6
"""

import argparse
import codecs
import copy
import hashlib
import json
import math
import random
import re
import socket
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_DIR = BASE_DIR / "configs"

PROMPT_FILE = (
    BASE_DIR
    / "prompts_mini"
    / "speculative_mini_v1_2.txt"
)

SCHEMA_FILE = (
    BASE_DIR
    / "schemas_mini"
    / "asi_scenario_schema_mini.json"
)

PARAMETER_FILE = (
    CONFIG_DIR
    / "asi_parameter_schema.json"
)

DATABASE_FILE = (
    BASE_DIR
    / "data_mini"
    / "oasios_scenarios.db"
)

OLLAMA_URL = "http://localhost:11434/api/chat"

DEFAULT_MODEL = "qwen3:4b"

GENERATION_METHOD = "ai"

GENERATOR_NAME = "OASIOS_MINI"

GENERATOR_VERSION = "1.3.2"

SCHEMA_VERSION = "1.2.0"

PROMPT_VERSION = "1.2.0"

MAX_GENERATION_ATTEMPTS = 3

LLM_TIMEOUT = 600

MIN_NARRATIVE_WORDS = 400

MAX_NARRATIVE_WORDS = 700

DEFAULT_TEMPERATURE = 0.8


# ============================================================
# EXCEPTIONS
# ============================================================

class ScenarioError(Exception):
    pass


class ParameterValidationError(ScenarioError):
    pass


class LLMGenerationError(ScenarioError):
    pass


class ScenarioValidationError(ScenarioError):
    pass


# ============================================================
# UTILITIES
# ============================================================

def utc_now():

    return datetime.now(timezone.utc).isoformat()


def count_words(text):

    return len(
        re.findall(r"\b[\w'-]+\b", text)
    )


def stable_hash(data):

    serialized = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_json_file(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def load_prompt():

    if not PROMPT_FILE.exists():

        raise FileNotFoundError(
            f"Prompt not found: {PROMPT_FILE}"
        )

    prompt = PROMPT_FILE.read_text(
        encoding="utf-8"
    ).strip()

    if not prompt:

        raise ValueError("Prompt file is empty.")

    return prompt


def load_parameter_configuration():

    configuration = load_json_file(
        PARAMETER_FILE
    )

    if not isinstance(configuration, dict):

        raise ParameterValidationError(
            "Parameter configuration must be an object."
        )

    if not isinstance(
        configuration.get("parameters"),
        dict
    ):

        raise ParameterValidationError(
            "Parameter configuration must contain "
            "a parameters object."
        )

    return configuration


# ============================================================
# SCHEMA SYNCHRONIZATION
# ============================================================

def synchronize_scenario_schema(schema):

    schema = copy.deepcopy(schema)

    properties = schema.setdefault(
        "properties", {}
    )

    pathway = properties.setdefault(
        "development_pathway",
        {
            "type": "object",
            "properties": {},
            "required": []
        }
    )

    pp = pathway.setdefault("properties", {})

    pathway["required"] = [
        "narrative",
        "causal_mechanisms",
        "timeline",
        "turning_point",
        "alternative_pathway",
        "human_strategic_responses",
        "feedback_loops",
        "uncertainties"
    ]

    pp["causal_mechanisms"] = {
        "type": "array",
        "minItems": 3,
        "items": {
            "type": "object",
            "required": [
                "cause",
                "effect",
                "parameter_interaction"
            ],
            "properties": {
                "cause": {
                    "type": "string",
                    "minLength": 10
                },
                "effect": {
                    "type": "string",
                    "minLength": 10
                },
                "parameter_interaction": {
                    "type": "string",
                    "minLength": 10
                }
            },
            "additionalProperties": False
        }
    }

    pp["alternative_pathway"] = {
        "type": "object",
        "required": [
            "trigger_condition",
            "actors",
            "development",
            "outcome"
        ],
        "properties": {
            "trigger_condition": {
                "type": "string",
                "minLength": 10
            },
            "actors": {
                "type": "string",
                "minLength": 10
            },
            "development": {
                "type": "string",
                "minLength": 10
            },
            "outcome": {
                "type": "string",
                "minLength": 10
            }
        },
        "additionalProperties": False
    }

    pp["human_strategic_responses"] = {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "required": [
                "actor",
                "motivation",
                "information_available",
                "decision",
                "consequences"
            ],
            "properties": {
                "actor": {
                    "type": "string",
                    "minLength": 10
                },
                "motivation": {
                    "type": "string",
                    "minLength": 10
                },
                "information_available": {
                    "type": "string",
                    "minLength": 10
                },
                "decision": {
                    "type": "string",
                    "minLength": 10
                },
                "consequences": {
                    "type": "string",
                    "minLength": 10
                }
            },
            "additionalProperties": False
        }
    }

    pp["feedback_loops"] = {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "required": [
                "type",
                "mechanism",
                "effect",
                "conditions"
            ],
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["positive", "negative"]
                },
                "mechanism": {
                    "type": "string",
                    "minLength": 10
                },
                "effect": {
                    "type": "string",
                    "minLength": 10
                },
                "conditions": {
                    "type": "string",
                    "minLength": 10
                }
            },
            "additionalProperties": False
        }
    }

    pp["narrative"] = {
        "type": "string",
        "minLength": 100
    }

    pp["timeline"] = {
        "type": "array",
        "minItems": 2,
        "items": {
            "type": "object",
            "required": ["year", "event"],
            "properties": {
                "year": {
                    "type": "integer",
                    "minimum": 1900,
                    "maximum": 9999
                },
                "event": {
                    "type": "string",
                    "minLength": 5
                }
            },
            "additionalProperties": False
        }
    }

    pp["turning_point"] = {
        "type": "string",
        "minLength": 20
    }

    pp["uncertainties"] = {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "required": [
                "description",
                "category"
            ],
            "properties": {
                "description": {
                    "type": "string",
                    "minLength": 5
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "technological",
                        "economic",
                        "institutional",
                        "political",
                        "strategic",
                        "scientific",
                        "model"
                    ]
                }
            },
            "additionalProperties": False
        }
    }

    pathway["additionalProperties"] = False

    validation_schema = properties.setdefault(
        "validation",
        {
            "type": "object",
            "properties": {},
            "additionalProperties": False
        }
    )

    validation_properties = validation_schema.setdefault(
        "properties", {}
    )

    validation_status = {
        "type": "string",
        "enum": [
            "passed",
            "failed",
            "uncertain",
            "not_checked"
        ]
    }

    validation_fields = [
        "structural",
        "parameter_consistency",
        "causal_consistency",
        "temporal_consistency",
        "impact_consistency",
        "asi_characterization",
        "human_strategic_responses",
        "feedback_loops",
        "alternative_pathway",
        "assumptions"
    ]

    for field in validation_fields:

        validation_properties[field] = copy.deepcopy(
            validation_status
        )

    validation_schema["properties"] = validation_properties

    validation_schema["additionalProperties"] = False

    schema["properties"] = properties

    return schema


# ============================================================
# GENERATION SCHEMA
# ============================================================

def create_generation_schema(schema):

    generation_schema = copy.deepcopy(schema)

    allowed_fields = [
        "title",
        "scenario_type",
        "premise",
        "asi_profile",
        "development_pathway",
        "assumptions",
        "impacts"
    ]

    generation_schema["properties"] = {
        key: value
        for key, value in generation_schema.get(
            "properties", {}
        ).items()
        if key in allowed_fields
    }

    generation_schema["required"] = allowed_fields

    generation_schema["additionalProperties"] = False

    generation_schema.pop("allOf", None)
    generation_schema.pop("$id", None)
    generation_schema.pop("$schema", None)

    return generation_schema


# ============================================================
# PARAMETER CONFIGURATION VALIDATION
# ============================================================

def validate_parameter_configuration(configuration):

    parameters = configuration.get("parameters", {})

    required_parameters = {
        "origin",
        "development",
        "architecture",
        "substrate",
        "deployment",
        "autonomy",
        "agency",
        "alignment",
        "opacity",
        "oversight",
        "goal",
        "impact_domains"
    }

    missing = required_parameters - set(parameters)

    if missing:

        raise ParameterValidationError(
            "Missing required parameters: "
            + ", ".join(sorted(missing))
        )

    for name, definition in parameters.items():

        if not isinstance(definition, dict):

            raise ParameterValidationError(
                f"Invalid definition: {name}"
            )

        parameter_type = definition.get("type")

        if parameter_type == "categorical":

            options = definition.get("options")

            if (
                not isinstance(options, list)
                or not options
                or not all(isinstance(x, str) for x in options)
            ):

                raise ParameterValidationError(
                    f"Invalid categorical options: {name}"
                )

            if len(options) != len(set(options)):

                raise ParameterValidationError(
                    f"Duplicate categorical options: {name}"
                )

        elif parameter_type == "numeric":

            minimum = definition.get("minimum")
            maximum = definition.get("maximum")
            precision = definition.get("precision", 2)

            if (
                isinstance(minimum, bool)
                or isinstance(maximum, bool)
                or not isinstance(minimum, (int, float))
                or not isinstance(maximum, (int, float))
                or not math.isfinite(minimum)
                or not math.isfinite(maximum)
                or minimum > maximum
            ):

                raise ParameterValidationError(
                    f"Invalid numeric range: {name}"
                )

            if (
                isinstance(precision, bool)
                or not isinstance(precision, int)
                or precision < 0
            ):

                raise ParameterValidationError(
                    f"Invalid precision: {name}"
                )

        elif parameter_type == "multi_select":

            options = definition.get("options")
            minimum = definition.get("minimum_selections")
            maximum = definition.get("maximum_selections")

            if (
                not isinstance(options, list)
                or not options
                or not all(isinstance(x, str) for x in options)
            ):

                raise ParameterValidationError(
                    f"Invalid multi-select options: {name}"
                )

            if len(options) != len(set(options)):

                raise ParameterValidationError(
                    f"Duplicate multi-select options: {name}"
                )

            if (
                isinstance(minimum, bool)
                or isinstance(maximum, bool)
                or not isinstance(minimum, int)
                or not isinstance(maximum, int)
                or not 1 <= minimum <= maximum <= len(options)
            ):

                raise ParameterValidationError(
                    f"Invalid multi-select limits: {name}"
                )

        else:

            raise ParameterValidationError(
                f"Unsupported parameter type: {parameter_type}"
            )

    return True


# ============================================================
# PARAMETER GENERATION
# ============================================================

def generate_parameters(configuration):

    params = {}

    for name, definition in configuration["parameters"].items():

        parameter_type = definition["type"]

        if parameter_type == "categorical":

            params[name] = random.choice(
                definition["options"]
            )

        elif parameter_type == "numeric":

            value = random.uniform(
                definition["minimum"],
                definition["maximum"]
            )

            params[name] = round(
                value,
                definition.get("precision", 2)
            )

        elif parameter_type == "multi_select":

            selection_count = random.randint(
                definition["minimum_selections"],
                definition["maximum_selections"]
            )

            params[name] = sorted(
                random.sample(
                    definition["options"],
                    selection_count
                )
            )

    return params


# ============================================================
# PARAMETER VALIDATION
# ============================================================

def validate_parameters(params, configuration):

    if not isinstance(params, dict):

        raise ParameterValidationError(
            "Parameters must be a dictionary."
        )

    definitions = configuration["parameters"]

    if set(params) != set(definitions):

        raise ParameterValidationError(
            "Parameter keys do not match configuration."
        )

    for name, definition in definitions.items():

        value = params[name]

        parameter_type = definition["type"]

        if parameter_type == "categorical":

            if value not in definition["options"]:

                raise ParameterValidationError(
                    f"Invalid categorical parameter: {name}"
                )

        elif parameter_type == "numeric":

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not definition["minimum"] <= value
                <= definition["maximum"]
            ):

                raise ParameterValidationError(
                    f"Invalid numeric parameter: {name}"
                )

        elif parameter_type == "multi_select":

            if not isinstance(value, list):

                raise ParameterValidationError(
                    f"{name} must be a list."
                )

            minimum = definition["minimum_selections"]
            maximum = definition["maximum_selections"]

            if not minimum <= len(value) <= maximum:

                raise ParameterValidationError(
                    f"Invalid selection count: {name}"
                )

            if len(value) != len(set(value)):

                raise ParameterValidationError(
                    f"Duplicate selections: {name}"
                )

            if not set(value).issubset(
                set(definition["options"])
            ):

                raise ParameterValidationError(
                    f"Invalid selection: {name}"
                )

    return True


# ============================================================
# PARAMETER TO ASI PROFILE MAPPING
# ============================================================

def map_parameters_to_profile(params):

    origin_mapping = {
        "corporate_research": "corporate",
        "government_program": "state",
        "open_source_ecosystem": "open_source",
        "scientific_research": "academic",
        "autonomous_development": "emergent"
    }

    architecture_mapping = {
        "transformer_based": "monolithic",
        "multi_agent": "swarm",
        "hybrid": "hybrid",
        "neuromorphic": "hybrid",
        "distributed": "distributed"
    }

    autonomy_mapping = {
        "low": "limited",
        "medium": "high",
        "high": "full"
    }

    alignment_mapping = {
        "low": "misaligned",
        "medium": "partially_aligned",
        "high": "aligned"
    }

    def level(value):

        if value <= 0.33:
            return "low"

        if value <= 0.66:
            return "medium"

        return "high"

    profile = {

        "origin": origin_mapping[
            params["origin"]
        ],

        "architecture": architecture_mapping[
            params["architecture"]
        ],

        "autonomy": autonomy_mapping[
            level(params["autonomy"])
        ],

        "alignment": alignment_mapping[
            level(params["alignment"])
        ],

        "oversight": params["oversight"],

        "capabilities": [],

        "goals": params["goal"]

    }

    return profile


# ============================================================
# LLM GENERATION — ROBUST LIVE STREAMING
# ============================================================

def generate_with_llm(
    params,
    model,
    schema,
    temperature,
    seed=None,
    correction=None
):

    system_prompt = load_prompt()

    expected_profile = map_parameters_to_profile(
        params
    )

    generation_schema = create_generation_schema(
        schema
    )

    user_prompt = f"""

Generate one complete speculative ASI scenario.

AUTHORITATIVE EXPERIMENTAL PARAMETERS:

{json.dumps(params, indent=2, ensure_ascii=False)}

REQUIRED ASI PROFILE:

{json.dumps(expected_profile, indent=2, ensure_ascii=False)}

GENERATION JSON SCHEMA:

{json.dumps(generation_schema, indent=2, ensure_ascii=False)}

MANDATORY STRUCTURAL REQUIREMENTS:

1. Follow the supplied JSON Schema exactly.
2. Return one complete JSON object.
3. Preserve every supplied experimental parameter.
4. Do not modify numerical parameter values.
5. Reproduce the required categorical ASI profile exactly.
6. Reproduce the supplied primary goal exactly.
7. Keep all development pathway fields nested.
8. Never flatten nested objects.
9. Do not generate generator-controlled fields.
10. Do not generate genetic_algorithm.
11. Do not add unsupported fields.

MANDATORY ANALYTICAL REQUIREMENTS:

12. Explain all important parameter interactions.
13. Distinguish autonomy from agency.
14. Distinguish alignment from oversight.
15. Distinguish opacity from misalignment.
16. Distinguish intrinsic capability from effective power.
17. Generate a coherent chronological development pathway.
18. Explain how the system develops its capabilities.
19. Explain how capabilities translate into effective power.
20. Include at least three distinct causal mechanisms.
21. Each causal mechanism must contain:
    cause, effect, parameter_interaction.
22. Include at least one feedback loop.
23. Explain whether feedback loops amplify or stabilize development.
24. Include at least one consequential turning point.
25. Include at least one plausible alternative pathway.
26. Include at least one consequential human strategic response.
27. Explain the motivations and consequences of that response.
28. Include at least two chronological timeline events.
29. Include at least two explicit assumptions.
30. Include explicit uncertainties.
31. Represent EVERY supplied impact domain.
32. Do not introduce impact domains absent from parameters.
33. Explain why the resulting system qualifies as ASI.
34. Distinguish ASI capabilities from effective power.
35. Include uncertainty about ASI classification where appropriate.
36. Generate a narrative of 400-700 words.
37. Ensure structured fields agree with the narrative.
38. Distinguish established capabilities, plausible extrapolations
    and speculative developments.
39. Do not invent empirical evidence or citations.
40. Do not present the scenario as a prediction.
41. Return valid JSON only.

The Python generator injects:

- id
- schema_version
- metadata
- parameter_profile
- validation

Do not generate these fields.

Return one complete JSON object.
"""

    if correction:

        user_prompt += f"""

PREVIOUS GENERATION FAILED VALIDATION.

VALIDATION ERRORS:

{correction}

Correct every identified error.

Preserve all authoritative experimental parameters.

Preserve the required ASI profile.

Preserve the required JSON hierarchy.

Ensure all structured fields agree with the narrative.

Return the complete corrected JSON object.
"""

    options = {
        "temperature": temperature
    }

    if seed is not None:

        options["seed"] = seed

    payload = {

        "model": model,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        "stream": True,

        "format": generation_schema,

        "options": options

    }

    request = Request(

        OLLAMA_URL,

        data=json.dumps(
            payload,
            ensure_ascii=False
        ).encode("utf-8"),

        headers={
            "Content-Type": "application/json"
        },

        method="POST"

    )

    # --------------------------------------------------------
    # LIVE DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("OASIOS MINI — LIVE SCENARIO GENERATION")

    print("=" * 75)

    print("Model:", model)

    print("Temperature:", temperature)

    print("Streaming: ENABLED")

    print("\nEXPERIMENTAL PARAMETERS:\n")

    print(
        json.dumps(
            params,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nREQUIRED ASI PROFILE:\n")

    print(
        json.dumps(
            expected_profile,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\n" + "=" * 75)

    if correction:

        print("CORRECTION GENERATION")

        print("\nPREVIOUS VALIDATION ERRORS:\n")

        print(correction)

    else:

        print("INITIAL SCENARIO GENERATION")

    print("\n" + "=" * 75)

    print("\nGENERATED SCENARIO — LIVE OUTPUT:\n")

    # --------------------------------------------------------
    # STREAMING STATE
    # --------------------------------------------------------

    generated_content = []

    total_chunks = 0

    total_characters = 0

    decoder = codecs.getincrementaldecoder(
        "utf-8"
    )()

    buffer = ""

    generation_finished = False

    # --------------------------------------------------------
    # STREAM EVENT PROCESSOR
    # --------------------------------------------------------

    def process_event(line):

        nonlocal total_chunks
        nonlocal total_characters
        nonlocal generation_finished

        line = line.strip()

        if not line:
            return

        line = line.lstrip("\ufeff")

        try:

            event = json.loads(line)

        except json.JSONDecodeError as exc:

            raise LLMGenerationError(
                "Cannot parse Ollama streaming event. "
                f"Details: {exc}. "
                f"Received: {line[:1000]}"
            ) from exc

        if not isinstance(event, dict):

            raise LLMGenerationError(
                "Unexpected Ollama event structure."
            )

        if event.get("error"):

            raise LLMGenerationError(
                f"Ollama error: {event['error']}"
            )

        message = event.get(
            "message",
            {}
        )

        if not isinstance(message, dict):

            raise LLMGenerationError(
                "Invalid Ollama message structure."
            )

        chunk = message.get(
            "content",
            ""
        )

        if chunk:

            if not isinstance(chunk, str):

                raise LLMGenerationError(
                    "Ollama generated non-text content."
                )

            generated_content.append(chunk)

            total_chunks += 1

            total_characters += len(chunk)

            print(
                chunk,
                end="",
                flush=True
            )

        if event.get("done", False):

            generation_finished = True

    # --------------------------------------------------------
    # STREAMING REQUEST
    # --------------------------------------------------------

    try:

        with urlopen(
            request,
            timeout=LLM_TIMEOUT
        ) as response:

            print(
                "\nConnection established. "
                "Waiting for generation...\n",
                flush=True
            )

            while True:

                raw_chunk = response.read1(4096)

                if not raw_chunk:

                    break

                decoded_chunk = decoder.decode(
                    raw_chunk
                )

                buffer += decoded_chunk

                while "\n" in buffer:

                    line, buffer = buffer.split(
                        "\n",
                        1
                    )

                    process_event(line)

            # Process remaining UTF-8 data.

            buffer += decoder.decode(
                b"",
                final=True
            )

            if buffer.strip():

                process_event(buffer)

            if total_chunks == 0:

                raise LLMGenerationError(
                    "Ollama returned no generated content."
                )

            if not generation_finished:

                raise LLMGenerationError(
                    "Ollama stream ended without a completion event. "
                    "The generated response may be incomplete."
                )

    except HTTPError as exc:

        error_body = exc.read().decode(
            "utf-8",
            errors="replace"
        )

        raise LLMGenerationError(
            f"Ollama HTTP error {exc.code}: {error_body}"
        ) from exc

    except (
        socket.timeout,
        TimeoutError
    ) as exc:

        raise LLMGenerationError(
            "Ollama request timed out."
        ) from exc

    except URLError as exc:

        raise LLMGenerationError(
            f"Cannot connect to Ollama: {exc.reason}"
        ) from exc

    except UnicodeDecodeError as exc:

        raise LLMGenerationError(
            f"Invalid UTF-8 streaming response: {exc}"
        ) from exc

    # --------------------------------------------------------
    # RECONSTRUCT RESPONSE
    # --------------------------------------------------------

    content = "".join(
        generated_content
    )

    if not content.strip():

        raise LLMGenerationError(
            "Ollama returned empty content."
        )

    print("\n\n" + "=" * 75)

    print("LIVE GENERATION COMPLETED")

    print("=" * 75)

    print("Received chunks:", total_chunks)

    print("Generated characters:", total_characters)

    print("Generated words:", count_words(content))

    print("Stream completed:", generation_finished)

    print("=" * 75)

    return content


# ============================================================
# JSON PARSING
# ============================================================

def parse_scenario(raw_output):

    try:

        scenario = json.loads(raw_output)

    except json.JSONDecodeError as exc:

        raise ScenarioValidationError(
            f"Invalid JSON: {exc}"
        ) from exc

    if not isinstance(scenario, dict):

        raise ScenarioValidationError(
            "Scenario must be a JSON object."
        )

    return scenario


# ============================================================
# GENERATION STRUCTURAL VALIDATION
# ============================================================

def validate_generation_structure(
    scenario,
    generation_schema
):

    from jsonschema import (
        Draft7Validator,
        FormatChecker
    )

    validator = Draft7Validator(
        generation_schema,
        format_checker=FormatChecker()
    )

    errors = sorted(
        validator.iter_errors(scenario),
        key=lambda error: (
            list(map(str, error.absolute_path)),
            error.message
        )
    )

    if errors:

        messages = []

        for error in errors:

            location = ".".join(
                str(part)
                for part in error.absolute_path
            )

            messages.append(
                f"{location or 'root'}: {error.message}"
            )

        raise ScenarioValidationError(
            "; ".join(messages)
        )

    return True


# ============================================================
# GENERATOR-CONTROLLED FIELDS
# ============================================================

def add_generator_fields(
    scenario,
    params,
    scenario_id,
    model,
    temperature,
    seed,
    attempt
):

    timestamp = utc_now()

    scenario["id"] = scenario_id

    scenario["schema_version"] = SCHEMA_VERSION

    scenario["parameter_profile"] = params.copy()

    scenario["metadata"] = {

        "created_at": timestamp,

        "updated_at": timestamp,

        "generation_method": GENERATION_METHOD,

        "generator": (
            f"{GENERATOR_NAME}:{GENERATOR_VERSION}"
        ),

        "version": 1,

        "model": model,

        "prompt_version": PROMPT_VERSION,

        "random_seed": seed,

        "temperature": temperature,

        "generation_attempts": attempt

    }

    return scenario


# ============================================================
# FULL JSON SCHEMA VALIDATION
# ============================================================

def validate_json_schema(scenario, schema):

    from jsonschema import (
        Draft7Validator,
        FormatChecker
    )

    validator = Draft7Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = sorted(
        validator.iter_errors(scenario),
        key=lambda error: (
            list(map(str, error.absolute_path)),
            error.message
        )
    )

    if errors:

        messages = []

        for error in errors:

            location = ".".join(
                str(part)
                for part in error.absolute_path
            )

            messages.append(
                f"{location or 'root'}: {error.message}"
            )

        raise ScenarioValidationError(
            "; ".join(messages)
        )

    return True


# ============================================================
# PARAMETER CONSISTENCY VALIDATION
# ============================================================

def validate_parameter_consistency(scenario, params):

    errors = []

    expected_profile = map_parameters_to_profile(
        params
    )

    actual_profile = scenario.get(
        "asi_profile",
        {}
    )

    for field, expected in expected_profile.items():

        actual = actual_profile.get(field)

        if field == "capabilities":
            continue

        if actual != expected:

            errors.append(
                f"ASI profile mismatch: {field}. "
                f"Expected {expected}, received {actual}."
            )

    actual_parameters = scenario.get(
        "parameter_profile",
        {}
    )

    if actual_parameters != params:

        errors.append(
            "Parameter profile does not match "
            "the original randomized parameters."
        )

    if actual_profile.get("goals") != params["goal"]:

        errors.append(
            "ASI goals do not reproduce the primary goal."
        )

    for name in (
        "autonomy",
        "agency",
        "alignment",
        "opacity"
    ):

        value = params[name]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):

            errors.append(
                f"Invalid numerical parameter: {name}"
            )

    if errors:

        raise ScenarioValidationError(
            "; ".join(errors)
        )

    return True


# ============================================================
# NARRATIVE VALIDATION
# ============================================================

def validate_narrative(scenario):

    narrative = (
        scenario.get(
            "development_pathway",
            {}
        ).get(
            "narrative",
            ""
        )
    )

    if not isinstance(narrative, str):

        raise ScenarioValidationError(
            "Narrative must be a string."
        )

    words = count_words(narrative)

    if not (
        MIN_NARRATIVE_WORDS
        <= words
        <= MAX_NARRATIVE_WORDS
    ):

        raise ScenarioValidationError(
            f"Narrative contains {words} words; "
            f"expected {MIN_NARRATIVE_WORDS}-"
            f"{MAX_NARRATIVE_WORDS}."
        )

    return True


# ============================================================
# ASI CHARACTERIZATION VALIDATION
# ============================================================

def validate_asi_characterization(scenario):

    profile = scenario.get(
        "asi_profile",
        {}
    )

    characterization = profile.get(
        "asi_characterization",
        ""
    )

    if not isinstance(characterization, str):

        raise ScenarioValidationError(
            "ASI characterization must be a string."
        )

    if len(characterization.strip()) < 50:

        raise ScenarioValidationError(
            "ASI characterization is insufficient."
        )

    capabilities = profile.get(
        "capabilities",
        []
    )

    if (
        not isinstance(capabilities, list)
        or len(capabilities) < 2
    ):

        raise ScenarioValidationError(
            "At least two ASI capabilities are required."
        )

    for capability in capabilities:

        if (
            not isinstance(capability, str)
            or len(capability.strip()) < 10
        ):

            raise ScenarioValidationError(
                "ASI capabilities must contain "
                "meaningful descriptions."
            )

    goals = profile.get("goals")

    if not isinstance(goals, str) or not goals:

        raise ScenarioValidationError(
            "ASI goals must be specified."
        )

    return True


# ============================================================
# CAUSAL VALIDATION
# ============================================================

def validate_causal_consistency(scenario):

    pathway = scenario.get(
        "development_pathway",
        {}
    )

    mechanisms = pathway.get(
        "causal_mechanisms",
        []
    )

    if not isinstance(mechanisms, list) or len(mechanisms) < 3:

        raise ScenarioValidationError(
            "At least three causal mechanisms are required."
        )

    seen = set()

    for index, mechanism in enumerate(mechanisms):

        if not isinstance(mechanism, dict):

            raise ScenarioValidationError(
                f"Causal mechanism {index + 1} must be an object."
            )

        for field in (
            "cause",
            "effect",
            "parameter_interaction"
        ):

            value = mechanism.get(field)

            if (
                not isinstance(value, str)
                or len(value.strip()) < 10
            ):

                raise ScenarioValidationError(
                    f"Causal mechanism {index + 1} "
                    f"has an insufficient {field}."
                )

        key = (
            mechanism["cause"].lower().strip(),
            mechanism["effect"].lower().strip()
        )

        if key in seen:

            raise ScenarioValidationError(
                "Duplicate causal mechanisms detected."
            )

        seen.add(key)

    turning_point = pathway.get(
        "turning_point",
        ""
    )

    if (
        not isinstance(turning_point, str)
        or len(turning_point.strip()) < 20
    ):

        raise ScenarioValidationError(
            "A meaningful turning point is required."
        )

    return True


# ============================================================
# TEMPORAL VALIDATION
# ============================================================

def validate_temporal_consistency(scenario):

    timeline = (
        scenario.get(
            "development_pathway",
            {}
        ).get(
            "timeline",
            []
        )
    )

    if not isinstance(timeline, list) or len(timeline) < 2:

        raise ScenarioValidationError(
            "At least two timeline events are required."
        )

    years = []

    for index, event in enumerate(timeline):

        if not isinstance(event, dict):

            raise ScenarioValidationError(
                f"Timeline event {index + 1} must be an object."
            )

        year = event.get("year")

        description = event.get("event", "")

        if (
            isinstance(year, bool)
            or not isinstance(year, int)
        ):

            raise ScenarioValidationError(
                f"Timeline event {index + 1} "
                "must contain an integer year."
            )

        if (
            not isinstance(description, str)
            or len(description.strip()) < 5
        ):

            raise ScenarioValidationError(
                f"Timeline event {index + 1} "
                "has an insufficient description."
            )

        years.append(year)

    if years != sorted(years):

        raise ScenarioValidationError(
            "Timeline must be chronological."
        )

    return True


# ============================================================
# IMPACT CONSISTENCY VALIDATION
# ============================================================

def validate_impact_consistency(scenario, params):

    impacts = scenario.get("impacts", [])

    if not isinstance(impacts, list) or not impacts:

        raise ScenarioValidationError(
            "At least one impact is required."
        )

    selected_domains = set(
        params["impact_domains"]
    )

    generated_domains = []

    for index, impact in enumerate(impacts):

        if not isinstance(impact, dict):

            raise ScenarioValidationError(
                f"Impact {index + 1} must be an object."
            )

        domain = impact.get("domain")

        description = impact.get("description", "")

        if domain not in selected_domains:

            raise ScenarioValidationError(
                f"Impact domain '{domain}' was not selected."
            )

        if (
            not isinstance(description, str)
            or len(description.strip()) < 5
        ):

            raise ScenarioValidationError(
                f"Impact {index + 1} "
                "has an insufficient description."
            )

        generated_domains.append(domain)

    if len(generated_domains) != len(set(generated_domains)):

        raise ScenarioValidationError(
            "Duplicate impact domains detected."
        )

    missing_domains = (
        selected_domains - set(generated_domains)
    )

    if missing_domains:

        raise ScenarioValidationError(
            "Missing selected impact domains: "
            + ", ".join(sorted(missing_domains))
        )

    if set(generated_domains) != selected_domains:

        raise ScenarioValidationError(
            "Generated impact domains do not exactly "
            "match selected parameter domains."
        )

    return True


# ============================================================
# FEEDBACK LOOP VALIDATION
# ============================================================

def validate_feedback_loops(scenario):

    loops = scenario.get(
        "development_pathway",
        {}
    ).get(
        "feedback_loops",
        []
    )

    if not isinstance(loops, list) or not loops:

        raise ScenarioValidationError(
            "At least one feedback loop is required."
        )

    for index, loop in enumerate(loops):

        if not isinstance(loop, dict):

            raise ScenarioValidationError(
                f"Feedback loop {index + 1} must be an object."
            )

        if loop.get("type") not in (
            "positive",
            "negative"
        ):

            raise ScenarioValidationError(
                f"Feedback loop {index + 1} has an invalid type."
            )

        for field in (
            "mechanism",
            "effect",
            "conditions"
        ):

            value = loop.get(field)

            if (
                not isinstance(value, str)
                or len(value.strip()) < 10
            ):

                raise ScenarioValidationError(
                    f"Feedback loop {index + 1} "
                    f"has an insufficient {field}."
                )

    return True


# ============================================================
# HUMAN STRATEGIC RESPONSE VALIDATION
# ============================================================

def validate_human_strategic_responses(scenario):

    responses = scenario.get(
        "development_pathway",
        {}
    ).get(
        "human_strategic_responses",
        []
    )

    if not isinstance(responses, list) or not responses:

        raise ScenarioValidationError(
            "At least one human strategic response is required."
        )

    required_fields = (
        "actor",
        "motivation",
        "information_available",
        "decision",
        "consequences"
    )

    for index, response in enumerate(responses):

        if not isinstance(response, dict):

            raise ScenarioValidationError(
                f"Human response {index + 1} must be an object."
            )

        for field in required_fields:

            value = response.get(field)

            if (
                not isinstance(value, str)
                or len(value.strip()) < 10
            ):

                raise ScenarioValidationError(
                    f"Human response {index + 1} "
                    f"has an insufficient {field}."
                )

    return True


# ============================================================
# ALTERNATIVE PATHWAY VALIDATION
# ============================================================

def validate_alternative_pathway(scenario):

    alternative = scenario.get(
        "development_pathway",
        {}
    ).get(
        "alternative_pathway"
    )

    if not isinstance(alternative, dict):

        raise ScenarioValidationError(
            "Alternative pathway must be an object."
        )

    for field in (
        "trigger_condition",
        "actors",
        "development",
        "outcome"
    ):

        value = alternative.get(field)

        if (
            not isinstance(value, str)
            or len(value.strip()) < 10
        ):

            raise ScenarioValidationError(
                f"Alternative pathway has an insufficient {field}."
            )

    return True


# ============================================================
# ASSUMPTION VALIDATION
# ============================================================

def validate_assumptions(scenario):

    assumptions = scenario.get(
        "assumptions",
        []
    )

    if not isinstance(assumptions, list) or len(assumptions) < 2:

        raise ScenarioValidationError(
            "At least two assumptions are required."
        )

    for index, assumption in enumerate(assumptions):

        if not isinstance(assumption, dict):

            raise ScenarioValidationError(
                f"Assumption {index + 1} must be an object."
            )

        description = assumption.get(
            "description",
            ""
        )

        confidence = assumption.get("confidence")

        if (
            not isinstance(description, str)
            or len(description.strip()) < 5
        ):

            raise ScenarioValidationError(
                f"Assumption {index + 1} "
                "has an insufficient description."
            )

        if confidence not in (
            "low",
            "medium",
            "high"
        ):

            raise ScenarioValidationError(
                f"Assumption {index + 1} "
                "has an invalid confidence level."
            )

    return True


# ============================================================
# UNCERTAINTY VALIDATION
# ============================================================

def validate_uncertainties(scenario):

    uncertainties = scenario.get(
        "development_pathway",
        {}
    ).get(
        "uncertainties",
        []
    )

    allowed_categories = {
        "technological",
        "economic",
        "institutional",
        "political",
        "strategic",
        "scientific",
        "model"
    }

    if not isinstance(uncertainties, list) or not uncertainties:

        raise ScenarioValidationError(
            "At least one uncertainty is required."
        )

    for index, uncertainty in enumerate(uncertainties):

        if not isinstance(uncertainty, dict):

            raise ScenarioValidationError(
                f"Uncertainty {index + 1} must be an object."
            )

        description = uncertainty.get(
            "description",
            ""
        )

        category = uncertainty.get("category")

        if (
            not isinstance(description, str)
            or len(description.strip()) < 5
        ):

            raise ScenarioValidationError(
                f"Uncertainty {index + 1} "
                "has an insufficient description."
            )

        if category not in allowed_categories:

            raise ScenarioValidationError(
                f"Uncertainty {index + 1} "
                "has an invalid category."
            )

    return True


# ============================================================
# COMPLETE SEMANTIC VALIDATION
# ============================================================

def validate_semantics(scenario, params):

    validation_results = {

        "structural": "not_checked",

        "parameter_consistency": "not_checked",

        "causal_consistency": "not_checked",

        "temporal_consistency": "not_checked",

        "impact_consistency": "not_checked",

        "asi_characterization": "not_checked",

        "human_strategic_responses": "not_checked",

        "feedback_loops": "not_checked",

        "alternative_pathway": "not_checked",

        "assumptions": "not_checked"

    }

    validate_narrative(scenario)

    validate_parameter_consistency(
        scenario,
        params
    )

    validation_results["parameter_consistency"] = "passed"

    validate_asi_characterization(scenario)

    validation_results["asi_characterization"] = "passed"

    validate_causal_consistency(scenario)

    validation_results["causal_consistency"] = "passed"

    validate_temporal_consistency(scenario)

    validation_results["temporal_consistency"] = "passed"

    validate_impact_consistency(
        scenario,
        params
    )

    validation_results["impact_consistency"] = "passed"

    validate_human_strategic_responses(scenario)

    validation_results["human_strategic_responses"] = "passed"

    validate_feedback_loops(scenario)

    validation_results["feedback_loops"] = "passed"

    validate_alternative_pathway(scenario)

    validation_results["alternative_pathway"] = "passed"

    validate_assumptions(scenario)

    validation_results["assumptions"] = "passed"

    validate_uncertainties(scenario)

    return validation_results


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_database():

    DATABASE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(
        DATABASE_FILE,
        timeout=30
    ) as connection:

        connection.execute("""

            CREATE TABLE IF NOT EXISTS scenarios (

                id TEXT PRIMARY KEY,

                title TEXT NOT NULL,

                scenario_type TEXT NOT NULL,

                generation_method TEXT NOT NULL,

                schema_version TEXT NOT NULL,

                created_at TEXT NOT NULL,

                model TEXT NOT NULL,

                parameters TEXT NOT NULL,

                parameter_hash TEXT NOT NULL,

                prompt_version TEXT NOT NULL,

                random_seed INTEGER,

                generation_attempts INTEGER NOT NULL,

                scenario TEXT NOT NULL,

                validation_details TEXT NOT NULL,

                validation_status TEXT NOT NULL

            )

        """)

        existing_columns = {

            row[1]

            for row in connection.execute(
                "PRAGMA table_info(scenarios)"
            ).fetchall()

        }

        migrations = {

            "parameter_hash": "TEXT NOT NULL DEFAULT ''",

            "prompt_version": (
                "TEXT NOT NULL DEFAULT '1.0.0'"
            ),

            "random_seed": "INTEGER",

            "generation_attempts": (
                "INTEGER NOT NULL DEFAULT 1"
            ),

            "validation_details": (
                "TEXT NOT NULL DEFAULT '{}'"
            )

        }

        for column, definition in migrations.items():

            if column not in existing_columns:

                connection.execute(
                    f"ALTER TABLE scenarios "
                    f"ADD COLUMN {column} {definition}"
                )

        connection.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_scenarios_created_at
            ON scenarios(created_at)

        """)

        connection.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_scenarios_parameter_hash
            ON scenarios(parameter_hash)

        """)

        connection.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_scenarios_validation
            ON scenarios(validation_status)

        """)

        connection.commit()


# ============================================================
# DATABASE PERSISTENCE
# ============================================================

def save_scenario(
    scenario,
    params,
    model,
    validation_results
):

    metadata = scenario["metadata"]

    parameter_hash = stable_hash(params)

    with sqlite3.connect(
        DATABASE_FILE,
        timeout=30
    ) as connection:

        connection.execute("""

            INSERT INTO scenarios (

                id,
                title,
                scenario_type,
                generation_method,
                schema_version,
                created_at,
                model,
                parameters,
                parameter_hash,
                prompt_version,
                random_seed,
                generation_attempts,
                scenario,
                validation_details,
                validation_status

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, (

            scenario["id"],

            scenario["title"],

            scenario["scenario_type"],

            metadata["generation_method"],

            scenario["schema_version"],

            metadata["created_at"],

            model,

            json.dumps(
                params,
                ensure_ascii=False
            ),

            parameter_hash,

            metadata["prompt_version"],

            metadata["random_seed"],

            metadata["generation_attempts"],

            json.dumps(
                scenario,
                ensure_ascii=False
            ),

            json.dumps(
                validation_results,
                ensure_ascii=False
            ),

            "passed"

        ))

        connection.commit()


# ============================================================
# COMPLETE GENERATION PIPELINE
# ============================================================

def generate_scenario(
    model,
    schema,
    generation_schema,
    configuration,
    temperature,
    seed=None
):

    scenario_id = str(uuid.uuid4())

    print(
        "\nGenerating speculative ASI scenario..."
    )

    print("ID:", scenario_id)

    # --------------------------------------------------------
    # 1. GENERATE PARAMETERS
    # --------------------------------------------------------

    params = generate_parameters(
        configuration
    )

    validate_parameters(
        params,
        configuration
    )

    print("\nParameters generated and validated.")

    print(
        json.dumps(
            params,
            indent=2,
            ensure_ascii=False
        )
    )

    # --------------------------------------------------------
    # 2. GENERATE SCENARIO SEED
    # --------------------------------------------------------

    scenario_seed = None

    if seed is not None:

        scenario_seed = random.randint(
            0,
            2**31 - 1
        )

    # --------------------------------------------------------
    # 3. RETRY MECHANISM
    # --------------------------------------------------------

    correction = None

    scenario = None

    validation_results = None

    for attempt in range(
        1,
        MAX_GENERATION_ATTEMPTS + 1
    ):

        print(
            f"\nLLM generation attempt "
            f"{attempt}/{MAX_GENERATION_ATTEMPTS}..."
        )

        try:

            raw_output = generate_with_llm(

                params=params,

                model=model,

                schema=schema,

                temperature=temperature,

                seed=scenario_seed,

                correction=correction

            )

            # ------------------------------------------------
            # 4. PARSE JSON
            # ------------------------------------------------

            scenario = parse_scenario(
                raw_output
            )

            # ------------------------------------------------
            # 5. VALIDATE GENERATION STRUCTURE
            # ------------------------------------------------

            validate_generation_structure(
                scenario,
                generation_schema
            )

            print(
                "\nGeneration structure validation passed."
            )

            # ------------------------------------------------
            # 6. INJECT GENERATOR FIELDS
            # ------------------------------------------------

            scenario = add_generator_fields(

                scenario=scenario,

                params=params,

                scenario_id=scenario_id,

                model=model,

                temperature=temperature,

                seed=scenario_seed,

                attempt=attempt

            )

            # ------------------------------------------------
            # 7. FULL SCHEMA VALIDATION
            # ------------------------------------------------

            validate_json_schema(
                scenario,
                schema
            )

            print(
                "Initial full-schema validation passed."
            )

            # ------------------------------------------------
            # 8. SEMANTIC VALIDATION
            # ------------------------------------------------

            validation_results = validate_semantics(
                scenario,
                params
            )

            validation_results["structural"] = "passed"

            # ------------------------------------------------
            # 9. ATTACH VALIDATION RESULTS
            # ------------------------------------------------

            scenario["validation"] = {

                **validation_results,

                "review_notes": [],

                "validated_at": utc_now()

            }

            # ------------------------------------------------
            # 10. FINAL SCHEMA VALIDATION
            # ------------------------------------------------

            validate_json_schema(
                scenario,
                schema
            )

            print(
                "Final structural validation passed."
            )

            print(
                "Semantic validation passed."
            )

            break

        except ScenarioValidationError as exc:

            correction = str(exc)

            print(
                "\nScenario rejected:",
                correction
            )

            if attempt == MAX_GENERATION_ATTEMPTS:

                raise ScenarioValidationError(
                    "Maximum generation attempts exceeded: "
                    + correction
                ) from exc

        except LLMGenerationError:

            raise

    else:

        raise ScenarioValidationError(
            "Scenario generation failed."
        )

    # --------------------------------------------------------
    # 11. SAVE SCENARIO
    # --------------------------------------------------------

    save_scenario(

        scenario=scenario,

        params=params,

        model=model,

        validation_results=validation_results

    )

    # --------------------------------------------------------
    # 12. REPORT
    # --------------------------------------------------------

    print("\nScenario successfully generated.")

    print("Title:", scenario["title"])

    print("ID:", scenario_id)

    print("Model:", model)

    print("Generation attempts:", attempt)

    print("Parameter hash:", stable_hash(params))

    print("LLM seed:", scenario_seed)

    print("Database:", DATABASE_FILE)

    return scenario


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "OASIOS MINI v1.3.2 "
            "Parameter-Preserving ASI Scenario Generator"
        )

    )

    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of scenarios to generate."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Ollama model name."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible experiments."
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="LLM generation temperature."
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # ARGUMENT VALIDATION
    # --------------------------------------------------------

    if args.count < 1:

        parser.error(
            "--count must be at least 1."
        )

    if not 0 <= args.temperature <= 2:

        parser.error(
            "--temperature must be between 0 and 2."
        )

    if not args.model.strip():

        parser.error(
            "--model cannot be empty."
        )

    # --------------------------------------------------------
    # RANDOM SEED
    # --------------------------------------------------------

    if args.seed is not None:

        random.seed(args.seed)

    # --------------------------------------------------------
    # STARTUP INFORMATION
    # --------------------------------------------------------

    print(
        "\n========== OASIOS MINI v1.3.2 =========="
    )

    print("Model:", args.model)

    print("Generator version:", GENERATOR_VERSION)

    print("Schema version:", SCHEMA_VERSION)

    print("Prompt version:", PROMPT_VERSION)

    print("Temperature:", args.temperature)

    print("Seed:", args.seed)

    print("Requested scenarios:", args.count)

    print("Parameter configuration:", PARAMETER_FILE)

    print("Prompt:", PROMPT_FILE)

    print("Schema:", SCHEMA_FILE)

    print("Database:", DATABASE_FILE)

    print("Ollama endpoint:", OLLAMA_URL)

    # --------------------------------------------------------
    # LOAD PARAMETER CONFIGURATION
    # --------------------------------------------------------

    try:

        configuration = load_parameter_configuration()

        validate_parameter_configuration(
            configuration
        )

        print(
            "\nParameter configuration loaded:",
            configuration.get("schema_version")
        )

    except Exception as exc:

        parser.error(
            f"Cannot load parameter configuration: {exc}"
        )

    # --------------------------------------------------------
    # LOAD JSON SCHEMA
    # --------------------------------------------------------

    try:

        schema = load_json_file(
            SCHEMA_FILE
        )

    except Exception as exc:

        parser.error(
            f"Cannot load schema: {exc}"
        )

    # --------------------------------------------------------
    # VALIDATE SCHEMA VERSION
    # --------------------------------------------------------

    if schema.get("$id") and not isinstance(
        schema.get("$id"),
        str
    ):

        parser.error(
            "Invalid JSON Schema identifier."
        )

    schema_version = schema.get(
        "properties",
        {}
    ).get(
        "schema_version",
        {}
    ).get(
        "const"
    )

    if schema_version != SCHEMA_VERSION:

        parser.error(
            f"Incompatible schema version: {schema_version}. "
            f"Expected {SCHEMA_VERSION}. "
            "Update asi_scenario_schema_mini.json."
        )

    # --------------------------------------------------------
    # SYNCHRONIZE SCHEMA
    # --------------------------------------------------------

    try:

        schema = synchronize_scenario_schema(
            schema
        )

        print(
            "\nScenario schema synchronized successfully."
        )

        generation_schema = create_generation_schema(
            schema
        )

        print(
            "Generation schema created successfully."
        )

    except Exception as exc:

        parser.error(
            f"Schema synchronization failed: {exc}"
        )

    # --------------------------------------------------------
    # VALIDATE SCHEMA
    # --------------------------------------------------------

    try:

        from jsonschema import Draft7Validator

        Draft7Validator.check_schema(schema)

        Draft7Validator.check_schema(generation_schema)

    except ImportError:

        parser.error(
            "Install jsonschema: pip install jsonschema"
        )

    except Exception as exc:

        parser.error(
            f"Invalid JSON Schema: {exc}"
        )

    # --------------------------------------------------------
    # VERIFY PROMPT
    # --------------------------------------------------------

    try:

        prompt = load_prompt()

        print("\nPrompt loaded successfully.")

        if "OASIOS MINI v1.2" not in prompt:

            print(
                "WARNING: Prompt version header "
                "does not identify OASIOS MINI v1.2."
            )

    except Exception as exc:

        parser.error(
            f"Cannot load prompt: {exc}"
        )

    # --------------------------------------------------------
    # INITIALIZE DATABASE
    # --------------------------------------------------------

    try:

        init_database()

        print(
            "\nDatabase initialized successfully."
        )

    except sqlite3.Error as exc:

        parser.error(
            f"Database initialization failed: {exc}"
        )

    # --------------------------------------------------------
    # GENERATION LOOP
    # --------------------------------------------------------

    successful = 0

    failed = 0

    for index in range(args.count):

        print(
            f"\n========== SCENARIO "
            f"{index + 1}/{args.count} =========="
        )

        try:

            generate_scenario(

                model=args.model,

                schema=schema,

                generation_schema=generation_schema,

                configuration=configuration,

                temperature=args.temperature,

                seed=args.seed

            )

            successful += 1

        except Exception as exc:

            failed += 1

            print(
                "\nGeneration failed:",
                str(exc)
            )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print(
        "\n========== GENERATION SUMMARY =========="
    )

    print("Generator:", GENERATOR_NAME)

    print("Version:", GENERATOR_VERSION)

    print("Prompt version:", PROMPT_VERSION)

    print("Schema version:", SCHEMA_VERSION)

    print("Successful:", successful)

    print("Failed:", failed)

    print("Database:", DATABASE_FILE)

    print(
        "========================================="
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
