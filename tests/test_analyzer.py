#!/usr/bin/env python3
"""Unit tests for OASIOS analyzer modules."""

import unittest

from oasios.analyzer.core_analyzer import ScenarioAnalyzer
from oasios.analyzer.generator_ga import breed_new_generation
from oasios.analyzer.linkage import get_signal_alignment_score
from oasios.analyzer.probabilistic_risk_assessor import calculate_emergence_probability


class TestAnalyzer(unittest.TestCase):
    def test_plausibility_index_and_select_parents(self):
        analyzer = ScenarioAnalyzer()
        params = {
            "architecture": "modular",
            "resilience": "robust",
            "oversight_effectiveness": "effective",
            "agency_level": 0.7,
            "alignment_score": 0.8,
        }
        pi = analyzer.get_plausibility_index("scen-1", params)
        self.assertGreaterEqual(pi, 0.0)
        self.assertLessEqual(pi, 1.0)

        pop = [
            {"id": "a", "plausibility_index": 0.2, "generation_parameters": params},
            {"id": "b", "plausibility_index": 0.9, "generation_parameters": params},
            {"id": "c", "plausibility_index": 0.5, "generation_parameters": params},
        ]
        parents = analyzer.select_parents(pop, num_parents_needed=2)
        self.assertEqual(len(parents), 2)

    def test_breed_new_generation_accepts_unified_generation_parameters(self):
        parents = [
            {
                "id": "p1",
                "generation_parameters": {
                    "agency_level": 0.4,
                    "architecture": "modular",
                },
            },
            {
                "id": "p2",
                "generation_parameters": {
                    "agency_level": 0.8,
                    "architecture": "hybrid",
                },
            },
        ]
        children = breed_new_generation(parents, mutation_rate=0.0)
        self.assertEqual(len(children), 1)
        self.assertIn("agency_level", children[0])

    def test_linkage_numeric_agency_and_alignment(self):
        score = get_signal_alignment_score(
            "scen-1",
            {"agency_level": 0.8, "alignment_score": 0.9},
        )
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_probabilistic_risk_assessor(self):
        prob = calculate_emergence_probability(
            {
                "agency_level": 0.7,
                "autonomy_degree": 0.6,
                "alignment_score": 0.5,
                "deceptiveness": 0.3,
                "development_dynamics": "hybrid",
            },
            precursor_intensity=0.5,
        )
        self.assertGreater(prob, 0.0)
        self.assertLessEqual(prob, 0.2)

    def test_coherence_score_range(self):
        from oasios.analyzer.linkage import calculate_target_coherence_score

        score = calculate_target_coherence_score(
            "scen-2",
            {
                "agency_level": 0.6,
                "autonomy_degree": 0.6,
                "alignment_score": 0.7,
                "deceptiveness": 0.2,
                "oversight_effectiveness": 0.65,
            },
        )
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_telemetry_and_pdf_report(self):
        import tempfile
        from pathlib import Path
        from oasios.analyzer.telemetry import collect_observatory_telemetry
        from report_generators.generate_report_v3 import build_pdf

        telemetry = collect_observatory_telemetry()
        self.assertIn("kpis", telemetry)
        self.assertIn("dim_stats", telemetry)
        with tempfile.TemporaryDirectory() as tmp:
            out_pdf = Path(tmp) / "test_report.pdf"
            build_pdf(out_pdf, telemetry=telemetry)
            self.assertTrue(out_pdf.exists())
            self.assertGreater(out_pdf.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
