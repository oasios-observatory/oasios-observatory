#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OASIOS LLM Client Quality Tests

Tests:
1. Word counting.
2. Duplicate detection.
3. Narrative completeness.
4. Output boundaries.
5. Invalid input handling.
6. Scenario context construction.
7. Revision prompt construction.
8. Ollama subprocess failures.
9. Model fallback.
10. Narrative revision.
"""

import pytest

from unittest.mock import patch

from oasios.common import llm_client


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def valid_params():

    return {
        "agency_level": 0.65,
        "autonomy_degree": 0.75,
        "alignment_score": 0.80,
        "opacity": 0.45,
        "deceptiveness": 0.20,
        "phenomenology_proxy_score": 0.30,
        "deployment_strategy": "gradual",
        "stated_goal": "Scientific research",
        "key_indicators": [
            "Institutional adoption",
            "Research automation",
        ],
    }


@pytest.fixture
def valid_timeline():

    return [
        {
            "phase": "Foundations",
            "years": "2020-2025",
            "description": "Initial technological foundations.",
        },
        {
            "phase": "Pivot Year",
            "years": "2026",
            "description": "A major strategic transition.",
        },
        {
            "phase": "Emergence",
            "years": "2027-2031",
            "description": "Emerging institutional consequences.",
        },
        {
            "phase": "Equilibrium",
            "years": "2032+",
            "description": "Long-term societal implications.",
        },
    ]


@pytest.fixture
def valid_narrative():

    return """
    The development of this system originated from
    institutional research and the gradual integration
    of distributed computational architecture.

    During the foundations period, research institutions
    established the technical and organizational conditions
    that eventually supported the emerging architecture.

    During the scaling period, organizations increasingly
    incorporated autonomous decision-support systems into
    their existing research and administrative structures.

    The pivot year represented a significant institutional
    transition. Organizations began evaluating the system
    as a distinct strategic capability rather than merely
    another computational tool.

    During the emergence window, the system influenced
    institutional coordination and economic decision-making.
    Its agency allowed it to affect selected organizational
    processes, while its autonomy determined the extent
    to which decisions could be made independently.

    Alignment remained an important constraint because
    the system's behavior depended on its intended objectives.
    Opacity complicated independent auditing, while
    deceptiveness introduced additional verification concerns.

    Gradual deployment created opportunities for institutional
    evaluation and incremental oversight. However, the quality
    of oversight remained important in determining whether
    emerging consequences could be identified and addressed.

    In the long-term equilibrium, organizations faced
    continuing questions about accountability, governance,
    institutional dependence, and the appropriate boundaries
    of autonomous decision-making.
    """


# ============================================================
# WORD COUNT TESTS
# ============================================================

class TestWordCounting:

    def test_normal_word_count(self):

        assert llm_client._count_words(
            "The system generates scenarios."
        ) == 4

    def test_empty_text(self):

        assert llm_client._count_words("") == 0

    def test_unicode_text(self):

        result = llm_client._count_words(
            "Artificial intelligence évolue rapidement."
        )

        assert result == 4


# ============================================================
# DUPLICATE DETECTION
# ============================================================

class TestDuplicateDetection:

    def test_adjacent_duplicate(self):

        text = "The system system operates."

        assert (
            llm_client._count_adjacent_duplicates(text)
            == 1
        )

    def test_multiple_duplicates(self):

        text = "The the system system evolves evolves."

        assert (
            llm_client._count_adjacent_duplicates(text)
            == 3
        )

    def test_case_insensitive_duplicates(self):

        text = "The THE system."

        assert (
            llm_client._count_adjacent_duplicates(text)
            == 1
        )

    def test_clean_text(self):

        text = "The system generates coherent narratives."

        assert (
            llm_client._count_adjacent_duplicates(text)
            == 0
        )


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def _make_long_valid_narrative() -> str:
    topics = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    subtopics = [
        "compute",
        "governance",
        "oversight",
        "alignment",
        "deployment",
        "resilience",
        "telemetry",
        "autonomy",
        "agency",
    ]
    return "\n\n".join(
        f"During stage {t}, researchers documented significant shifts in institutional coordination. "
        + " ".join(
            f"Evaluating {t} alongside {s} revealed new operational boundaries for autonomous systems."
            for s in subtopics
        )
        for t in topics
    )


class TestOutputValidation:

    def test_empty_output(self):

        valid, error = llm_client._validate_output("")

        assert valid is False
        assert "empty" in error.lower()

    def test_short_output(self):

        valid, error = llm_client._validate_output(
            "This narrative is too short."
        )

        assert valid is False
        assert "short" in error.lower()

    def test_valid_length_output(
        self,
        valid_narrative,
    ):

        # Repeat meaningful sentences to create
        # a sufficiently long synthetic test narrative.

        narrative = _make_long_valid_narrative()

        valid, error = llm_client._validate_output(
            narrative
        )

        assert valid is True
        assert error == ""

    def test_excessive_adjacent_duplicates(self):

        narrative = (
            " ".join(
                ["system system"] * 10
            )
        )

        narrative = (
            narrative + " "
            + " ".join(
                ["additional narrative"] * 200
            )
        )

        valid, error = llm_client._validate_output(
            narrative
        )

        assert valid is False
        assert "repeated words" in error.lower()


# ============================================================
# INPUT VALIDATION
# ============================================================

class TestInputValidation:

    def test_valid_inputs(
        self,
        valid_params,
        valid_timeline,
    ):

        result = llm_client._validate_inputs(
            "Test Scenario",
            valid_params,
            valid_timeline,
        )

        assert result is None

    def test_empty_title(
        self,
        valid_params,
        valid_timeline,
    ):

        result = llm_client._validate_inputs(
            "",
            valid_params,
            valid_timeline,
        )

        assert result is not None

    def test_invalid_params_type(
        self,
        valid_timeline,
    ):

        result = llm_client._validate_inputs(
            "Test",
            [],
            valid_timeline,
        )

        assert result is not None

    def test_empty_timeline(
        self,
        valid_params,
    ):

        result = llm_client._validate_inputs(
            "Test",
            valid_params,
            [],
        )

        assert result is not None

    def test_invalid_critical_metric(
        self,
        valid_params,
        valid_timeline,
    ):

        valid_params["agency_level"] = 1.5

        result = llm_client._validate_inputs(
            "Test",
            valid_params,
            valid_timeline,
        )

        assert result is not None

    def test_boolean_metric_rejected(
        self,
        valid_params,
        valid_timeline,
    ):

        valid_params["agency_level"] = True

        result = llm_client._validate_inputs(
            "Test",
            valid_params,
            valid_timeline,
        )

        assert result is not None

    def test_invalid_key_indicators(
        self,
        valid_params,
        valid_timeline,
    ):

        valid_params["key_indicators"] = "invalid"

        result = llm_client._validate_inputs(
            "Test",
            valid_params,
            valid_timeline,
        )

        assert result is not None


# ============================================================
# SCENARIO CONTEXT
# ============================================================

class TestScenarioContext:

    def test_context_contains_title(
        self,
        valid_params,
        valid_timeline,
    ):

        context = llm_client._build_scenario_context(
            title="Corporate Swarm ASI",
            params=valid_params,
            timeline=valid_timeline,
            critical_rows=[],
            all_parameter_rows=[],
            signals_text="Institutional adoption",
        )

        assert "Corporate Swarm ASI" in context

    def test_context_contains_timeline(
        self,
        valid_params,
        valid_timeline,
    ):

        context = llm_client._build_scenario_context(
            title="Test",
            params=valid_params,
            timeline=valid_timeline,
            critical_rows=[],
            all_parameter_rows=[],
            signals_text="Signals",
        )

        assert "Foundations" in context
        assert "Pivot Year" in context
        assert "Equilibrium" in context

    def test_context_contains_mandatory_constraints(
        self,
        valid_params,
        valid_timeline,
    ):

        context = llm_client._build_scenario_context(
            title="Test",
            params=valid_params,
            timeline=valid_timeline,
            critical_rows=[],
            all_parameter_rows=[],
            signals_text="Signals",
        )

        assert "MANDATORY SCENARIO CONSTRAINTS" in context
        assert "deployment strategy" in context.lower()


# ============================================================
# REVISION PROMPT
# ============================================================

class TestRevisionPrompt:

    def test_revision_contains_original_narrative(self):

        narrative = "Original scenario narrative."

        prompt = llm_client._build_revision_prompt(
            narrative=narrative,
            validation_error="Output too short.",
            title="Test Scenario",
        )

        assert narrative in prompt
        assert "Output too short" in prompt
        assert "Test Scenario" in prompt

    def test_revision_preserves_scenario_facts(self):

        prompt = llm_client._build_revision_prompt(
            narrative="Original narrative.",
            validation_error="Duplicate words.",
            title="Test",
        )

        assert "Preserve all valid established scenario facts" in prompt


# ============================================================
# GENERATE FUNCTION
# ============================================================

class TestGenerate:

    def test_empty_prompt(self):

        success, result, model = llm_client.generate(
            prompt="",
            model="llama3:8b",
            timeout=60,
        )

        assert success is False
        assert "Prompt" in result

    def test_invalid_model(self):

        success, result, model = llm_client.generate(
            prompt="Test",
            model="",
            timeout=60,
        )

        assert success is False

    def test_invalid_timeout(self):

        success, result, model = llm_client.generate(
            prompt="Test",
            model="llama3:8b",
            timeout=0,
        )

        assert success is False

    def test_boolean_timeout_rejected(self):

        success, result, model = llm_client.generate(
            prompt="Test",
            model="llama3:8b",
            timeout=True,
        )

        assert success is False


# ============================================================
# MODEL FALLBACK
# ============================================================

class TestModelFallback:

    @patch.object(
        llm_client,
        "generate",
    )
    def test_fallback_to_second_model(
        self,
        mock_generate,
        valid_params,
        valid_timeline,
        valid_narrative,
    ):

        mock_generate.side_effect = [
            (
                False,
                "First model unavailable.",
                "llama3:8b",
            ),
            (
                True,
                _make_long_valid_narrative(),
                "llama3:latest",
            ),
        ]

        with patch.object(
            llm_client,
            "AVAILABLE_MODELS",
            [
                ("llama3:8b", 60),
                ("llama3:latest", 60),
            ],
        ):

            success, result, model = (
                llm_client.generate_narrative(
                    title="Test Scenario",
                    params=valid_params,
                    timeline=valid_timeline,
                )
            )

        assert success is True
        assert model == "llama3:latest"

    @patch.object(
        llm_client,
        "generate",
    )
    def test_all_models_fail(
        self,
        mock_generate,
        valid_params,
        valid_timeline,
    ):

        mock_generate.return_value = (
            False,
            "Model unavailable.",
            "llama3:8b",
        )

        with patch.object(
            llm_client,
            "AVAILABLE_MODELS",
            [
                ("llama3:8b", 60),
            ],
        ):

            success, result, model = (
                llm_client.generate_narrative(
                    title="Test",
                    params=valid_params,
                    timeline=valid_timeline,
                )
            )

        assert success is False
        assert model == "none"
        assert "failed" in result.lower()


# ============================================================
# REVISION WORKFLOW
# ============================================================

class TestRevisionWorkflow:

    @patch.object(
        llm_client,
        "generate",
    )
    def test_revision_after_short_output(
        self,
        mock_generate,
        valid_params,
        valid_timeline,
        valid_narrative,
    ):

        mock_generate.side_effect = [
            (
                True,
                "Too short.",
                "llama3:8b",
            ),
            (
                True,
                _make_long_valid_narrative(),
                "llama3:8b",
            ),
        ]

        with patch.object(
            llm_client,
            "AVAILABLE_MODELS",
            [
                ("llama3:8b", 60),
            ],
        ):

            success, result, model = (
                llm_client.generate_narrative(
                    title="Test Scenario",
                    params=valid_params,
                    timeline=valid_timeline,
                )
            )

        assert success is True
        assert model == "llama3:8b"
        assert mock_generate.call_count == 2


# ============================================================
# END
# ============================================================
