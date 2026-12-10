#!/usr/bin/env python3
"""Unit tests for the OASIOS tracker database and scenario interface."""

import tempfile
import unittest
from pathlib import Path

from oasios.tracker.database_t import DatabaseManager
from oasios.tracker.scenario_interface_t import ScenarioInterface


class TestTrackerDatabaseAndInterface(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_precursors.db"
        self.db = DatabaseManager(str(self.db_path))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_insert_raw_event_and_provenance(self):
        inserted = self.db.insert_raw_event(
            event_id="evt-1",
            source_system="arxiv",
            raw_payload='{"title": "Test"}',
            collection_method="rss",
            retention_class="standard",
            event_hash="abc123",
        )
        self.assertTrue(inserted)
        dup = self.db.insert_raw_event(
            event_id="evt-1",
            source_system="arxiv",
            raw_payload='{"title": "Test"}',
            collection_method="rss",
            retention_class="standard",
            event_hash="abc123",
        )
        self.assertFalse(dup)

    def test_anomaly_group_and_scenario_seed(self):
        self.db.insert_anomaly_group(
            group_data={
                "group_id": "grp-1",
                "primary_type": "Emergent_Pattern_Candidate",
                "description": "Cross-domain compute and autonomy spike",
                "emergence_index_epsilon": 0.72,
                "coherence_kappa": 0.81,
                "cross_domain_span_xi": 0.65,
            },
            member_tuples=[],
        )
        si = ScenarioInterface()
        si.db = self.db
        groups = si.get_top_k_active_groups(5)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["group_id"], "grp-1")

        seed = si.generate_scenario_seed("grp-1")
        self.assertIsNotNone(seed)
        self.assertEqual(seed["source_group_id"], "grp-1")
        self.assertIn("scenario_variables", seed)


if __name__ == "__main__":
    unittest.main()
