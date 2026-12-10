#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for compatibility helpers, EV abbreviator, and fixed DB queries."""

import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from oasios.common import storage
from oasios.ev_generator.abbreviator_ev import abbreviate_ev


class TestStorageCompatAndFixes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_oasios.db"
        self.db_patch = patch.object(storage, "DB_PATH", self.db_path)
        self.db_patch.start()
        storage.init_db()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_next_ev_scenario_number_and_abbreviate(self):
        self.assertEqual(storage.get_next_ev_scenario_number(), 1)
        abbr = abbreviate_ev({"initial_origin": "corporate", "architecture": "modular"})
        self.assertTrue(abbr.endswith("-001"))

        sid = storage.save_scenario_ev(
            title="EV Test 1",
            params={"autonomy_degree": 0.5},
            narrative="Test narrative.",
            timeline=[],
            model_used="test-model",
            signals=["sig-1"],
        )
        self.assertTrue(uuid.UUID(sid))
        self.assertEqual(storage.get_next_ev_scenario_number(), 2)

    def test_get_scenarios_from_db_table_mapping(self):
        storage.save_scenario_ev(
            title="EV Only",
            params={},
            narrative="EV narrative.",
            timeline=[],
            model_used="test-model",
            signals=[],
        )
        ev_rows = storage.get_scenarios_from_db("ev_scenarios")
        s_rows = storage.get_scenarios_from_db("s_scenarios")
        self.assertEqual(len(ev_rows), 1)
        self.assertEqual(len(s_rows), 0)

    def test_update_scenario_index(self):
        sid = storage.save_scenario_ev(
            title="Index Test",
            params={},
            narrative="Test narrative.",
            timeline=[],
            model_used="test-model",
            signals=[],
        )
        storage.update_scenario_index(sid, 0.82)
        with storage.get_conn() as conn:
            row = conn.execute(
                "SELECT plausibility_index FROM scenario_evaluations WHERE scenario_id = ?",
                (sid,),
            ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["plausibility_index"], 0.82)


if __name__ == "__main__":
    unittest.main()
