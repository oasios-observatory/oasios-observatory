#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/config.py
"""
Centralized configuration for OASIOS Observatory.
"""

from pathlib import Path
from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parent.parent

# --- Configuration for OASIOS Precursor Tracker ---
TRACKER_DB_PATH = ROOT / "data" / "asi_precursors.db"

# Ensure the 'data' directory exists when the application starts
(ROOT / "data").mkdir(parents=True, exist_ok=True)


# --- Configuration for Ollama & Storage ---
class Settings(BaseSettings):
    ollama_timeout: int = 300
    ollama_preferred_model: str = "gemma3:4b"
    db_path: Path = ROOT / "data" / "asi_scenarios.db"
    schema_path: Path = ROOT / "schemas" / "asi_scenario_schema.json"
    log_level: str = "INFO"
    v3_db_path: Path = ROOT / "data" / "asi_precursors.db"

    model_config = {"env_file": ".env"}


settings = Settings()
