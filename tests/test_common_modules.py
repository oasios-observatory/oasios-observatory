#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""OASIOS Common Modules Integration Tests.

Tests:
- consistency.py
- constraints.py
- schema.py
- storage.py

Run: python -m unittest tests.test_common_modules -v
Or: python tests/test_common_modules.py

All database tests use temporary SQLite databases.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oasios.common.consistency import NarrativeChecker
from oasios.common.constraints import (
    enforce_parameter_relationships,
    ParameterConstraintError,
)
from oasios.common.schema import (
    SchemaManager,
    SchemaConfigurationError,
)

import oasios.common.schema as schema_module
import oasios.common.storage as storage


# ============================================================
# TEST FIXTURES
# ============================================================

def valid_parameters():
    """Return a valid OASIOS parameter configuration."""
    return {
        "autonomy_degree": 0.25,
        "agency_level": 0.30,
        "alignment_score": 0.70,
        "opacity": 0.50,
        "deceptiveness": 0.10,
        "autonomy_degree_confidence": 0.90,
        "agency_level_confidence": 0.85,
        "alignment_score_confidence": 0.80,
        "phenomenology_proxy_confidence": 0.60,
        "opacity_confidence": 0.80,
        "deceptiveness_confidence": 0.75,
        "goal_stability_confidence": 0.85,
        "autonomy_category": "partial",
        "agency_category": "partial",
        "initial_origin": "corporate",
        "oversight_type": "human",
        "oversight_effectiveness": "effective",
        "deployment_strategy": "public",
        "deployment_environment": "research laboratory",
        "impact_domains": [
            "economic",
            "scientific",
            "social",
        ],
        "mesa_goals": [
            "Improve scientific research",
            "Optimize resource allocation",
        ],
    }


def valid_scenario(scenario_id="test-scenario-001"):
    """Return a valid scenario."""
    return {
        "id": scenario_id,
        "title": "OASIOS Integration Test Scenario",
        "metadata": {
            "version": 1,
            "source": "test",
        },
        "scenario_content": {
            "title": "Integration Test",
            "narrative": (
                "The system operated under human oversight."
            ),
            "timeline": {
                "phases": [
                    {
                        "phase": "development",
                        "years": "2028-2030",
                    }
                ]
            },
        },
        "generation_parameters": valid_parameters(),
    }


# ============================================================
# CONSISTENCY TESTS
# ============================================================

class TestConsistency(unittest.TestCase):

    def setUp(self):
        self.params = valid_parameters()
        self.timeline = [
            {
                "phase": "initial development",
                "years": "2028-2030",
            },
            {
                "phase": "pivot",
                "years": "2035",
            },
        ]

    def test_valid_narrative(self):
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system remained under human oversight "
            "and gradually improved its research capabilities."
        )
        self.assertTrue(valid)
        self.assertEqual(failures, [])

    def test_low_autonomy_contradiction(self):
        self.params["autonomy_degree"] = 0.20
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system became fully autonomous."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_low_agency_contradiction(self):
        self.params["agency_level"] = 0.10
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system controlled critical infrastructure."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_low_opacity_contradiction(self):
        self.params["opacity"] = 0.10
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system became completely opaque."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_high_opacity_contradiction(self):
        self.params["opacity"] = 0.90
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system maintained complete operational transparency."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_alignment_contradiction(self):
        self.params["alignment_score"] = 0.10
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system was perfectly aligned."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_deceptiveness_contradiction(self):
        self.params["deceptiveness"] = 0.10
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system habitually deceived its operators."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_origin_contradiction(self):
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system initially originated as a state project."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_public_deployment_contradiction(self):
        self.params["deployment_strategy"] = "public"
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The system was secretly deployed."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_pivot_year_validation(self):
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The pivotal year was 2040."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_correct_pivot_year(self):
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "The pivotal year was 2035."
        )
        self.assertTrue(valid)
        self.assertEqual(failures, [])

    def test_invalid_parameters(self):
        self.params["autonomy_degree"] = 2.0
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check(
            "A test narrative."
        )
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_empty_narrative(self):
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        valid, failures = checker.check("")
        self.assertFalse(valid)
        self.assertTrue(failures)

    def test_consistency_report(self):
        checker = NarrativeChecker(
            self.params,
            self.timeline,
        )
        checker.check(
            "The system remained under human oversight."
        )
        report = checker.get_report()
        self.assertIn("valid", report)
        self.assertIn("failures", report)
        self.assertIn("warnings", report)
        self.assertIn("results", report)
        self.assertIn("input_errors", report)


# ============================================================
# PARAMETER CONSTRAINT TESTS
# ============================================================

class TestConstraints(unittest.TestCase):

    def setUp(self):
        self.params = valid_parameters()

    def test_valid_parameters(self):
        enforce_parameter_relationships(self.params)

    def test_invalid_autonomy_range(self):
        self.params["autonomy_degree"] = 1.5
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_boolean_numeric_parameter(self):
        self.params["agency_level"] = True
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_invalid_confidence(self):
        self.params["alignment_score_confidence"] = -0.1
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_oversight_inconsistency(self):
        self.params["oversight_type"] = "none"
        self.params["oversight_effectiveness"] = "effective"
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_autonomy_category_mismatch(self):
        self.params["autonomy_degree"] = 0.80
        self.params["autonomy_category"] = "partial"
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_agency_category_mismatch(self):
        self.params["agency_level"] = 0.90
        self.params["agency_category"] = "partial"
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_duplicate_impact_domains(self):
        self.params["impact_domains"] = [
            "economic",
            "economic",
        ]
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_empty_mesa_goals(self):
        self.params["mesa_goals"] = []
        enforce_parameter_relationships(self.params)

    def test_invalid_mesa_goals(self):
        self.params["mesa_goals"] = [
            "Valid goal",
            "",
        ]
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)

    def test_missing_deployment_environment(self):
        self.params["deployment_environment"] = ""
        with self.assertRaises(ParameterConstraintError):
            enforce_parameter_relationships(self.params)


# ============================================================
# SCHEMA TESTS
# ============================================================

class TestSchemaManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.schema_path = (
            Path(self.temp_dir.name) / "schema.json"
        )
        self.schema = {
            "$schema": (
                "http://json-schema.org/draft-07/schema#"
            ),
            "type": "object",
            "required": [
                "scenario",
            ],
            "properties": {
                "scenario": {
                    "$ref": "#/definitions/Scenario",
                },
            },
            "definitions": {
                "Scenario": {
                    "type": "object",
                    "required": [
                        "metrics",
                    ],
                    "properties": {
                        "metrics": {
                            "$ref": "#/definitions/Metrics",
                        },
                    },
                },
                "Metrics": {
                    "type": "object",
                    "properties": {
                        "score": {
                            "$ref": "#/definitions/Score",
                        },
                    },
                },
                "Score": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
            },
        }
        self._write_schema()
        self.settings_patch = patch.object(
            schema_module.settings,
            "schema_path",
            str(self.schema_path),
        )
        self.settings_patch.start()
        SchemaManager.invalidate()

    def tearDown(self):
        SchemaManager.invalidate()
        self.settings_patch.stop()
        self.temp_dir.cleanup()

    def _write_schema(self):
        self.schema_path.write_text(
            json.dumps(self.schema),
            encoding="utf-8",
        )

    def test_schema_loading(self):
        schema = SchemaManager.load()
        self.assertIsInstance(schema, dict)

    def test_required_properties(self):
        required = SchemaManager.get_required_properties()
        self.assertEqual(required, ["scenario"])

    def test_nested_reference_resolution(self):
        definition = SchemaManager.get_property_schema(
            "scenario.metrics.score"
        )
        self.assertEqual(definition["type"], "number")

    def test_numeric_bounds(self):
        bounds = SchemaManager.get_numeric_bounds(
            "scenario.metrics.score"
        )
        self.assertEqual(bounds, (0.0, 1.0))

    def test_valid_parameter(self):
        valid, errors = (
            SchemaManager.validate_parameter_value(
                "scenario.metrics.score",
                0.75,
            )
        )
        self.assertTrue(valid)
        self.assertEqual(errors, [])

    def test_invalid_parameter(self):
        valid, errors = (
            SchemaManager.validate_parameter_value(
                "scenario.metrics.score",
                1.5,
            )
        )
        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_complete_instance_validation(self):
        instance = {
            "scenario": {
                "metrics": {
                    "score": 0.85,
                },
            },
        }
        valid, errors = SchemaManager.validate(instance)
        self.assertTrue(valid)
        self.assertIsNone(errors)

    def test_invalid_complete_instance(self):
        instance = {
            "scenario": {
                "metrics": {
                    "score": 2.0,
                },
            },
        }
        valid, errors = SchemaManager.validate(instance)
        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_invalid_property_path(self):
        with self.assertRaises(KeyError):
            SchemaManager.get_property_schema(
                "scenario.nonexistent"
            )

    def test_external_reference_rejected(self):
        definition = {
            "$ref": "https://example.com/schema.json",
        }
        with self.assertRaises(SchemaConfigurationError):
            SchemaManager._resolve_reference(
                definition,
                self.schema,
            )

    def test_invalid_schema_rejected(self):
        self.schema = {
            "type": "invalid-schema-type",
        }
        self._write_schema()
        SchemaManager.invalidate()
        with self.assertRaises(SchemaConfigurationError):
            SchemaManager.load(force_reload=True)

    def test_cache_returns_independent_copies(self):
        first = SchemaManager.load()
        first["modified"] = True
        second = SchemaManager.load()
        self.assertNotIn("modified", second)


# ============================================================
# STORAGE TESTS
# ============================================================

class TestStorage(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = (
            Path(self.temp_dir.name) / "test_oasios.db"
        )
        self.db_patch = patch.object(
            storage,
            "DB_PATH",
            self.db_path,
        )
        self.db_patch.start()
        storage.init_db()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_database_initialization(self):
        self.assertTrue(self.db_path.exists())

    def test_save_and_retrieve_scenario(self):
        scenario = valid_scenario()
        scenario_id = storage.save_scenario(scenario)
        retrieved = storage.get_scenario(scenario_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["id"], scenario_id)
        self.assertIn("generation_parameters", retrieved)

    def test_save_custom_parameters(self):
        scenario = valid_scenario()
        params = valid_parameters()
        scenario_id = storage.save_scenario(
            scenario,
            parameters=params,
        )
        retrieved = storage.get_scenario(scenario_id)
        self.assertEqual(
            retrieved["generation_parameters"],
            params,
        )

    def test_missing_scenario(self):
        result = storage.get_scenario("nonexistent")
        self.assertIsNone(result)

    def test_duplicate_scenario_id(self):
        scenario = valid_scenario()
        storage.save_scenario(scenario)
        with self.assertRaises(Exception):
            storage.save_scenario(scenario)

    def test_invalid_scenario(self):
        with self.assertRaises(ValueError):
            storage.save_scenario({
                "id": "invalid",
            })

    def test_generation_run(self):
        run_id = storage.create_generation_run(
            generation_method="genetic_algorithm",
            configuration={
                "population_size": 20,
            },
            generation_number=1,
        )
        self.assertIsInstance(run_id, str)
        storage.finish_generation_run(
            run_id,
            status="completed",
        )

    def test_invalid_generation_method(self):
        with self.assertRaises(ValueError):
            storage.create_generation_run(
                generation_method="invalid",
            )

    def test_scenario_run_association(self):
        run_id = storage.create_generation_run(
            generation_method="speculative_mini_v1_1.txt",
        )
        scenario = valid_scenario()
        storage.save_scenario(
            scenario,
            run_id=run_id,
        )
        with storage.get_conn() as conn:
            row = conn.execute(
                """
                SELECT scenario_id
                FROM generation_run_scenarios
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(
            row["scenario_id"],
            scenario["id"],
        )

    def test_scenario_evaluation(self):
        scenario = valid_scenario()
        scenario_id = storage.save_scenario(scenario)
        storage.save_evaluation(
            scenario_id=scenario_id,
            plausibility_index=0.85,
            emergence_score=0.75,
            evidence_support=0.90,
            overall_fitness=0.82,
            risk_assessment={
                "risk": "moderate",
            },
            evaluation={
                "passed": True,
            },
        )
        population = storage.get_ga_population()
        self.assertEqual(len(population), 1)
        self.assertAlmostEqual(
            population[0]["overall_fitness"],
            0.82,
        )

    def test_evaluation_update(self):
        scenario = valid_scenario()
        scenario_id = storage.save_scenario(scenario)
        storage.save_evaluation(
            scenario_id,
            overall_fitness=0.50,
        )
        storage.save_evaluation(
            scenario_id,
            overall_fitness=0.90,
        )
        population = storage.get_ga_population()
        self.assertEqual(len(population), 1)
        self.assertAlmostEqual(
            population[0]["overall_fitness"],
            0.90,
        )

    def test_invalid_evaluation_metric(self):
        scenario = valid_scenario()
        scenario_id = storage.save_scenario(scenario)
        with self.assertRaises(ValueError):
            storage.save_evaluation(
                scenario_id,
                plausibility_index=1.5,
            )

    def test_lineage_tracking(self):
        parent = valid_scenario("parent-001")
        child = valid_scenario("child-001")
        storage.save_scenario(parent)
        storage.save_scenario(
            child,
            parent_ids=[parent["id"]],
            generation_number=1,
        )
        parents = storage.get_scenario_parents(child["id"])
        children = storage.get_scenario_children(parent["id"])
        self.assertEqual(parents, [parent["id"]])
        self.assertEqual(children, [child["id"]])

    def test_missing_parent_rolls_back_transaction(self):
        scenario = valid_scenario("rollback-test")
        with self.assertRaises(Exception):
            storage.save_scenario(
                scenario,
                parent_ids=["missing-parent"],
            )
        retrieved = storage.get_scenario(scenario["id"])
        self.assertIsNone(retrieved)

    def test_population_filter(self):
        scenario1 = valid_scenario("population-001")
        scenario2 = valid_scenario("population-002")
        storage.save_scenario(
            scenario1,
            generation_method="speculative_mini_v1_1.txt",
        )
        storage.save_scenario(
            scenario2,
            generation_method="evidence_based",
        )
        population = storage.get_ga_population(
            generation_methods=["speculative_mini_v1_1.txt"],
        )
        self.assertEqual(len(population), 1)
        self.assertEqual(
            population[0]["id"],
            "population-001",
        )

    def test_empty_population_methods(self):
        population = storage.get_ga_population(
            generation_methods=[],
        )
        self.assertEqual(population, [])

    def test_pagination_validation(self):
        with self.assertRaises(ValueError):
            storage.get_scenarios(limit=-1)

    def test_compatibility_function(self):
        scenario = valid_scenario("compatibility-test")
        scenario_id = storage.save_asi_scenario(scenario)
        retrieved = storage.get_scenario(scenario_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(
            retrieved["metadata"]["generation_method"],
            "speculative_mini_v1_1.txt",
        )


# ============================================================
# TEST RUNNER
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)