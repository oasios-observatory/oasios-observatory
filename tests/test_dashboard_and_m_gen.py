#!/usr/bin/env python3
"""Unit tests for unified m_generator storage and dashboard syntax."""

import ast
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from oasios.common import storage
from oasios.m_generator.storage_m import save_multi_asi_briefing


class TestDashboardAndMGen(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_oasios.db"
        self.db_patch = patch.object(storage, "DB_PATH", self.db_path)
        self.db_patch.start()
        storage.init_db()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_save_multi_asi_briefing_uses_unified_scenarios_table(self):
        sid = str(uuid.uuid4())
        saved_id = save_multi_asi_briefing(
            {
                "id": sid,
                "title": "ASI-1 vs ASI-2",
                "asis": [{"id": "asi-1"}, {"id": "asi-2"}],
                "scenario_content": {
                    "title": "ASI-1 vs ASI-2",
                    "narrative": "Multi-ASI interaction briefing.",
                },
            }
        )
        self.assertEqual(saved_id, sid)
        rows = storage.get_scenarios()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metadata"]["source"], "multi_asi_v3")
        self.assertEqual(rows[0]["metadata"]["asi_count"], 2)

    def test_dashboard_parses_cleanly(self):
        dash = (
            Path(__file__).resolve().parents[1]
            / "oasios"
            / "dashboard"
            / "dashboard.py"
        )
        ast.parse(dash.read_text(encoding="utf-8"), filename=str(dash))


if __name__ == "__main__":
    unittest.main()
