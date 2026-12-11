#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/common/storage.py

"""
OASIOS Unified Scenario Storage.

Supports:
    - Speculative scenarios
    - Evidence-based scenarios
    - Genetic algorithm scenarios
    - Scenario evaluation
    - GA lineage tracking
    - Generation run tracking

Provides transactional SQLite persistence and backward-compatible
storage interfaces.
"""

import json
import math
import os
import sqlite3
import uuid

from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Optional


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = Path(
    os.getenv(
        "OASIOS_DB_PATH",
        str(PROJECT_ROOT / "data" / "asi_scenarios.db"),
    )
)

ALLOWED_GENERATION_METHODS = {
    "speculative",
    "speculative_mini_v1_1.txt",
    "evidence_based",
    "genetic_algorithm",
    "multi_asi",
}


# ============================================================
# GENERAL HELPERS
# ============================================================


def _now() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def _json_dump(data: Any) -> str:
    """Serialize JSON-compatible data safely."""

    try:
        return json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
        )

    except (TypeError, ValueError) as exc:
        raise ValueError(f"Data is not valid JSON-compatible content: {exc}") from exc


def _json_load(
    data: Optional[str],
    default=None,
):
    """Deserialize stored JSON."""

    if data is None:
        return default

    try:
        return json.loads(data)

    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Stored database JSON is corrupted.") from exc


def _validate_identifier(
    value: Any,
    name: str,
) -> None:
    """Validate a database identifier."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _validate_limit_offset(
    limit: int,
    offset: int,
) -> None:
    """Validate pagination arguments."""

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("Offset must be a nonnegative integer.")


def _validate_metric(
    name: str,
    value: Optional[float],
) -> None:
    """Validate optional normalized evaluation metrics."""

    if value is None:
        return

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be a finite number " "between 0 and 1.")


# ============================================================
# DATABASE CONNECTION
# ============================================================


def get_conn() -> sqlite3.Connection:
    """Create a configured SQLite connection."""

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(
        str(DB_PATH),
        timeout=30,
    )

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")

    return conn


# ============================================================
# DATABASE INITIALIZATION
# ============================================================


def _ensure_scenarios_schema_migration(conn: sqlite3.Connection) -> None:
    """Ensure existing scenarios table has the current CHECK constraint and migrations table."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            id TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """
    )
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='scenarios'"
    ).fetchone()
    if not row or not row["sql"]:
        return

    table_sql = row["sql"]
    if "'speculative_mini_v1_1.txt'" in table_sql and "'multi_asi'" in table_sql:
        return

    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript(
        """
        CREATE TABLE scenarios_migrated (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            generation_method TEXT NOT NULL
                CHECK (
                    generation_method IN (
                        'speculative',
                        'speculative_mini_v1_1.txt',
                        'evidence_based',
                        'genetic_algorithm',
                        'multi_asi'
                    )
                ),
            scenario_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'generated'
        );
        INSERT INTO scenarios_migrated (
            id, title, generation_method, scenario_json, created_at, updated_at, status
        )
        SELECT id, title, generation_method, scenario_json, created_at, updated_at, status
        FROM scenarios;
        DROP TABLE scenarios;
        ALTER TABLE scenarios_migrated RENAME TO scenarios;
        CREATE INDEX IF NOT EXISTS idx_scenarios_method ON scenarios(generation_method);
        CREATE INDEX IF NOT EXISTS idx_scenarios_created ON scenarios(created_at);
        """
    )
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations (id, applied_at) VALUES (?, ?)",
        ("v1_scenarios_check_and_wal", _now()),
    )


def _ensure_scenarios_check_constraint(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='scenarios'"
    ).fetchone()
    if not row or not row[0]:
        return
    ddl = row[0]
    if "speculative_mini_v1_1.txt" in ddl and "multi_asi" in ddl:
        return
    conn.execute("PRAGMA foreign_keys = OFF;")
    conn.executescript(
        """
        CREATE TABLE scenarios_new (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            generation_method TEXT NOT NULL
                CHECK (
                    generation_method IN (
                        'speculative',
                        'speculative_mini_v1_1.txt',
                        'evidence_based',
                        'genetic_algorithm',
                        'multi_asi'
                    )
                ),
            scenario_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'generated'
        );
        INSERT INTO scenarios_new (id, title, generation_method, scenario_json, created_at, updated_at, status)
        SELECT id, title, generation_method, scenario_json, created_at, updated_at, status FROM scenarios;
        DROP TABLE scenarios;
        ALTER TABLE scenarios_new RENAME TO scenarios;
        """
    )
    conn.execute("PRAGMA foreign_keys = ON;")


def init_db() -> None:
    """Create all OASIOS database tables."""

    with get_conn() as conn:
        _ensure_scenarios_schema_migration(conn)
        conn.executescript(
            """

        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS scenarios (

            id TEXT PRIMARY KEY,

            title TEXT NOT NULL,

            generation_method TEXT NOT NULL
                CHECK (
                    generation_method IN (
                        'speculative',
                        'speculative_mini_v1_1.txt',
                        'evidence_based',
                        'genetic_algorithm',
                        'multi_asi'
                    )
                ),

            scenario_json TEXT NOT NULL,

            created_at TEXT NOT NULL,

            updated_at TEXT NOT NULL,

            status TEXT NOT NULL DEFAULT 'generated'

        );


        CREATE TABLE IF NOT EXISTS scenario_parameters (

            scenario_id TEXT PRIMARY KEY,

            parameters_json TEXT NOT NULL,

            FOREIGN KEY (scenario_id)
                REFERENCES scenarios(id)
                ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS scenario_evaluations (

            scenario_id TEXT PRIMARY KEY,

            plausibility_index REAL,

            emergence_score REAL,

            evidence_support REAL,

            overall_fitness REAL,

            risk_assessment_json TEXT,

            evaluation_json TEXT,

            evaluated_at TEXT,

            FOREIGN KEY (scenario_id)
                REFERENCES scenarios(id)
                ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS scenario_lineage (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            parent_id TEXT NOT NULL,

            offspring_id TEXT NOT NULL,

            relationship TEXT NOT NULL DEFAULT 'parent',

            generation INTEGER,

            created_at TEXT NOT NULL,

            UNIQUE(parent_id, offspring_id),

            CHECK(parent_id != offspring_id),

            FOREIGN KEY (parent_id)
                REFERENCES scenarios(id)
                ON DELETE CASCADE,

            FOREIGN KEY (offspring_id)
                REFERENCES scenarios(id)
                ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS generation_runs (

            id TEXT PRIMARY KEY,

            generation_method TEXT NOT NULL,

            generation_number INTEGER,

            configuration_json TEXT,

            status TEXT NOT NULL DEFAULT 'running',

            started_at TEXT NOT NULL,

            finished_at TEXT

        );


        CREATE TABLE IF NOT EXISTS generation_run_scenarios (

            run_id TEXT NOT NULL,

            scenario_id TEXT NOT NULL,

            role TEXT NOT NULL DEFAULT 'generated',

            PRIMARY KEY(run_id, scenario_id),

            FOREIGN KEY (run_id)
                REFERENCES generation_runs(id)
                ON DELETE CASCADE,

            FOREIGN KEY (scenario_id)
                REFERENCES scenarios(id)
                ON DELETE CASCADE

        );


        CREATE INDEX IF NOT EXISTS idx_scenarios_method
            ON scenarios(generation_method);

        CREATE INDEX IF NOT EXISTS idx_scenarios_created
            ON scenarios(created_at);

        CREATE INDEX IF NOT EXISTS idx_lineage_offspring
            ON scenario_lineage(offspring_id);

        CREATE INDEX IF NOT EXISTS idx_lineage_parent
            ON scenario_lineage(parent_id);

        CREATE INDEX IF NOT EXISTS idx_evaluations_fitness
            ON scenario_evaluations(overall_fitness);

        """
        )
        _ensure_scenarios_check_constraint(conn)


# ============================================================
# GENERATION RUNS
# ============================================================


def create_generation_run(
    generation_method: str,
    configuration: Optional[dict] = None,
    generation_number: Optional[int] = None,
) -> str:
    """Create a generation run."""

    if generation_method not in ALLOWED_GENERATION_METHODS:
        raise ValueError("Invalid generation method.")

    if configuration is not None and not isinstance(
        configuration,
        dict,
    ):
        raise TypeError("Generation configuration must be a dictionary.")

    if generation_number is not None and (
        isinstance(generation_number, bool)
        or not isinstance(generation_number, int)
        or generation_number < 0
    ):
        raise ValueError("Generation number must be a nonnegative integer.")

    run_id = str(uuid.uuid4())

    with get_conn() as conn:

        conn.execute(
            """
            INSERT INTO generation_runs (
                id,
                generation_method,
                generation_number,
                configuration_json,
                started_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                generation_method,
                generation_number,
                _json_dump(configuration or {}),
                _now(),
            ),
        )

    return run_id


def finish_generation_run(
    run_id: str,
    status: str = "completed",
) -> None:
    """Finish a generation run."""

    _validate_identifier(
        run_id,
        "Run ID",
    )

    if not isinstance(status, str) or not status.strip():
        raise ValueError("Generation status must be a nonempty string.")

    with get_conn() as conn:

        cursor = conn.execute(
            """
            UPDATE generation_runs

            SET
                status = ?,
                finished_at = ?

            WHERE id = ?
            """,
            (
                status,
                _now(),
                run_id,
            ),
        )

        if cursor.rowcount == 0:
            raise ValueError(f"Generation run not found: {run_id}")


# ============================================================
# SCENARIO STORAGE
# ============================================================


def save_scenario(
    scenario: dict,
    parameters: Optional[dict] = None,
    generation_method: Optional[str] = None,
    run_id: Optional[str] = None,
    parent_ids: Optional[list[str]] = None,
    generation_number: Optional[int] = None,
) -> str:
    """
    Save a complete scenario.

    Scenario, parameters, run association and lineage records
    are committed atomically.
    """

    if not isinstance(scenario, dict):
        raise TypeError("Scenario must be a dictionary.")

    scenario_id = scenario.get("id")

    _validate_identifier(
        scenario_id,
        "Scenario ID",
    )

    title = scenario.get("title")

    if not isinstance(title, str) or not title.strip():
        raise ValueError("Scenario requires a valid title.")

    metadata = scenario.get(
        "metadata",
        {},
    )

    if metadata is None:
        metadata = {}

    if not isinstance(metadata, dict):
        raise TypeError("Scenario metadata must be a dictionary.")

    if generation_method is None:

        generation_method = metadata.get(
            "generation_method",
            "speculative_mini_v1_1.txt",
        )

    if generation_method not in ALLOWED_GENERATION_METHODS:
        raise ValueError("Invalid generation method.")

    if parameters is None:
        parameters = scenario.get(
            "generation_parameters",
            {},
        )

    if not isinstance(parameters, dict):
        raise TypeError("Scenario parameters must be a dictionary.")

    if run_id is not None:
        _validate_identifier(
            run_id,
            "Run ID",
        )

    if parent_ids is None:
        parent_ids = []

    if not isinstance(parent_ids, list):
        raise TypeError("Parent IDs must be a list.")

    for parent_id in parent_ids:
        _validate_identifier(
            parent_id,
            "Parent ID",
        )

    if len(parent_ids) != len(set(parent_ids)):
        raise ValueError("Parent IDs must be unique.")

    if scenario_id in parent_ids:
        raise ValueError("A scenario cannot be its own parent.")

    if generation_number is not None and (
        isinstance(generation_number, bool)
        or not isinstance(generation_number, int)
        or generation_number < 0
    ):
        raise ValueError("Generation number must be a nonnegative integer.")

    now = _now()

    # Deep-copy through JSON serialization.
    # This also guarantees serializability.
    scenario = _json_load(_json_dump(scenario))

    parameters = _json_load(_json_dump(parameters))

    scenario.setdefault(
        "metadata",
        {},
    )

    scenario["metadata"]["generation_method"] = generation_method

    scenario["metadata"].setdefault(
        "created",
        now,
    )

    scenario["metadata"]["last_updated"] = now

    scenario_json = _json_dump(scenario)
    parameters_json = _json_dump(parameters)

    with get_conn() as conn:

        conn.execute(
            """
            INSERT INTO scenarios (
                id,
                title,
                generation_method,
                scenario_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_id,
                title.strip(),
                generation_method,
                scenario_json,
                now,
                now,
            ),
        )

        conn.execute(
            """
            INSERT INTO scenario_parameters (
                scenario_id,
                parameters_json
            )
            VALUES (?, ?)
            """,
            (
                scenario_id,
                parameters_json,
            ),
        )

        if run_id:

            conn.execute(
                """
                INSERT INTO generation_run_scenarios (
                    run_id,
                    scenario_id,
                    role
                )
                VALUES (?, ?, 'generated')
                """,
                (
                    run_id,
                    scenario_id,
                ),
            )

        for parent_id in parent_ids:

            conn.execute(
                """
                INSERT INTO scenario_lineage (
                    parent_id,
                    offspring_id,
                    generation,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    parent_id,
                    scenario_id,
                    generation_number,
                    now,
                ),
            )

    return scenario_id


# ============================================================
# SCENARIO RETRIEVAL
# ============================================================


def get_scenario(
    scenario_id: str,
) -> Optional[dict]:
    """Retrieve a scenario and its original parameters."""

    _validate_identifier(
        scenario_id,
        "Scenario ID",
    )

    with get_conn() as conn:

        row = conn.execute(
            """
            SELECT
                s.scenario_json,
                p.parameters_json

            FROM scenarios s

            LEFT JOIN scenario_parameters p
                ON s.id = p.scenario_id

            WHERE s.id = ?
            """,
            (scenario_id,),
        ).fetchone()

    if not row:
        return None

    scenario = _json_load(row["scenario_json"])

    if not isinstance(scenario, dict):
        raise ValueError("Stored scenario must be a JSON object.")

    scenario["generation_parameters"] = _json_load(
        row["parameters_json"],
        {},
    )

    return scenario


def get_scenarios(
    generation_method: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict]:
    """Retrieve scenarios with pagination."""

    _validate_limit_offset(
        limit,
        offset,
    )

    query = """
        SELECT id
        FROM scenarios
    """

    values = []

    if generation_method is not None:

        if generation_method not in ALLOWED_GENERATION_METHODS:
            raise ValueError("Invalid generation method.")

        query += """
            WHERE generation_method = ?
        """

        values.append(generation_method)

    query += """
        ORDER BY created_at DESC, id ASC
        LIMIT ? OFFSET ?
    """

    values.extend(
        [
            limit,
            offset,
        ]
    )

    with get_conn() as conn:

        rows = conn.execute(
            query,
            values,
        ).fetchall()

    results = []

    for row in rows:

        scenario = get_scenario(row["id"])

        if scenario is not None:
            results.append(scenario)

    return results


# ============================================================
# GA POPULATION RETRIEVAL
# ============================================================


def get_ga_population(
    generation_methods: Optional[list[str]] = None,
    min_plausibility: Optional[float] = None,
    limit: int = 100,
) -> list[dict]:
    """
    Retrieve evaluated scenarios and original parameters.

    Primary retrieval function for genetic algorithms.
    """

    if generation_methods is None:

        methods = sorted(ALLOWED_GENERATION_METHODS)

    else:

        if not isinstance(generation_methods, list):
            raise TypeError("Generation methods must be a list.")

        if not generation_methods:
            return []

        methods = list(dict.fromkeys(generation_methods))

        if any(method not in ALLOWED_GENERATION_METHODS for method in methods):
            raise ValueError("Invalid generation method in population query.")

    _validate_limit_offset(
        limit,
        0,
    )

    _validate_metric(
        "Minimum plausibility",
        min_plausibility,
    )

    placeholders = ",".join("?" for _ in methods)

    query = f"""
        SELECT
            s.id,
            s.scenario_json,
            p.parameters_json,
            e.plausibility_index,
            e.emergence_score,
            e.overall_fitness

        FROM scenarios s

        JOIN scenario_parameters p
            ON s.id = p.scenario_id

        LEFT JOIN scenario_evaluations e
            ON s.id = e.scenario_id

        WHERE s.generation_method IN ({placeholders})
    """

    values = list(methods)

    if min_plausibility is not None:

        query += """
            AND e.plausibility_index >= ?
        """

        values.append(min_plausibility)

    query += """
        ORDER BY
            COALESCE(e.overall_fitness, 0) DESC,
            s.created_at DESC,
            s.id ASC

        LIMIT ?
    """

    values.append(limit)

    with get_conn() as conn:

        rows = conn.execute(
            query,
            values,
        ).fetchall()

    population = []

    for row in rows:

        scenario = _json_load(row["scenario_json"])

        scenario["id"] = row["id"]

        scenario["params"] = _json_load(
            row["parameters_json"],
            {},
        )

        scenario["plausibility_index"] = (
            row["plausibility_index"] if row["plausibility_index"] is not None else 0.0
        )

        scenario["source_emergence_epsilon"] = (
            row["emergence_score"] if row["emergence_score"] is not None else 0.0
        )

        scenario["overall_fitness"] = (
            row["overall_fitness"] if row["overall_fitness"] is not None else 0.0
        )

        population.append(scenario)

    return population


# ============================================================
# SCENARIO EVALUATION
# ============================================================


def save_evaluation(
    scenario_id: str,
    plausibility_index: Optional[float] = None,
    emergence_score: Optional[float] = None,
    evidence_support: Optional[float] = None,
    overall_fitness: Optional[float] = None,
    risk_assessment: Optional[dict] = None,
    evaluation: Optional[dict] = None,
) -> None:
    """Save or update scenario evaluation."""

    _validate_identifier(
        scenario_id,
        "Scenario ID",
    )

    _validate_metric(
        "Plausibility index",
        plausibility_index,
    )

    _validate_metric(
        "Emergence score",
        emergence_score,
    )

    _validate_metric(
        "Evidence support",
        evidence_support,
    )

    _validate_metric(
        "Overall fitness",
        overall_fitness,
    )

    if risk_assessment is None:
        risk_assessment = {}

    if evaluation is None:
        evaluation = {}

    if not isinstance(risk_assessment, dict):
        raise TypeError("Risk assessment must be a dictionary.")

    if not isinstance(evaluation, dict):
        raise TypeError("Evaluation must be a dictionary.")

    risk_json = _json_dump(risk_assessment)
    evaluation_json = _json_dump(evaluation)

    with get_conn() as conn:

        conn.execute(
            """
            INSERT INTO scenario_evaluations (

                scenario_id,
                plausibility_index,
                emergence_score,
                evidence_support,
                overall_fitness,
                risk_assessment_json,
                evaluation_json,
                evaluated_at

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(scenario_id)

            DO UPDATE SET

                plausibility_index =
                    excluded.plausibility_index,

                emergence_score =
                    excluded.emergence_score,

                evidence_support =
                    excluded.evidence_support,

                overall_fitness =
                    excluded.overall_fitness,

                risk_assessment_json =
                    excluded.risk_assessment_json,

                evaluation_json =
                    excluded.evaluation_json,

                evaluated_at =
                    excluded.evaluated_at

            """,
            (
                scenario_id,
                plausibility_index,
                emergence_score,
                evidence_support,
                overall_fitness,
                risk_json,
                evaluation_json,
                _now(),
            ),
        )


# ============================================================
# GA LINEAGE RETRIEVAL
# ============================================================


def get_scenario_parents(
    scenario_id: str,
) -> list[str]:
    """Retrieve parent scenario IDs."""

    _validate_identifier(
        scenario_id,
        "Scenario ID",
    )

    with get_conn() as conn:

        rows = conn.execute(
            """
            SELECT parent_id

            FROM scenario_lineage

            WHERE offspring_id = ?

            ORDER BY id ASC
            """,
            (scenario_id,),
        ).fetchall()

    return [row["parent_id"] for row in rows]


def get_scenario_children(
    scenario_id: str,
) -> list[str]:
    """Retrieve offspring scenario IDs."""

    _validate_identifier(
        scenario_id,
        "Scenario ID",
    )

    with get_conn() as conn:

        rows = conn.execute(
            """
            SELECT offspring_id

            FROM scenario_lineage

            WHERE parent_id = ?

            ORDER BY id ASC
            """,
            (scenario_id,),
        ).fetchall()

    return [row["offspring_id"] for row in rows]


# ============================================================
# COMPATIBILITY HELPERS
# ============================================================


def get_scenarios_from_db(
    table_name: str = "scenarios",
) -> list[dict]:
    """
    Compatibility wrapper for the previous GA implementation.

    Maps legacy table_name values ('ev_scenarios', 's_scenarios') to the
    unified scenarios table's generation_method filter.
    """
    method_map = {
        "ev_scenarios": "evidence_based",
        "s_scenarios": "speculative_mini_v1_1.txt",
    }
    return get_scenarios(generation_method=method_map.get(table_name))


def get_next_ev_scenario_number() -> int:
    """Return the next 1-based sequential number for evidence-based scenarios."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM scenarios
            WHERE generation_method = 'evidence_based'
            """
        ).fetchone()
    return int(row["cnt"]) + 1 if row else 1


def update_scenario_index(
    scenario_id: str,
    plausibility_index: float,
) -> None:
    """Persist or update a scenario's plausibility_index in scenario_evaluations."""
    _validate_identifier(scenario_id, "scenario_id")
    score = float(plausibility_index)
    save_evaluation(
        scenario_id=scenario_id,
        plausibility_index=score,
        emergence_score=0.0,
        evidence_support=0.0,
        overall_fitness=score,
    )


def save_asi_scenario(
    scenario: dict,
    table_name: Optional[str] = None,
) -> str:
    """Compatibility wrapper for the old speculative_mini_v1_1.txt generator."""

    return save_scenario(
        scenario=scenario,
        parameters=scenario.get(
            "generation_parameters",
            {},
        ),
        generation_method="speculative_mini_v1_1.txt",
    )


def save_scenario_ev(
    title: str,
    params: dict,
    narrative: str,
    timeline: list,
    model_used: str,
    signals: list,
    generation_origin: str = "EVIDENCE",
) -> str:
    """Compatibility wrapper for the evidence-based generator."""

    now = _now()

    scenario = {
        "id": str(uuid.uuid4()),
        "title": title,
        "metadata": {
            "created": now,
            "last_updated": now,
            "version": 1,
            "source": "generated",
            "generation_method": "evidence_based",
            "provenance": {
                "model_used": model_used or "unknown",
                "generation_origin": generation_origin,
                "signals": signals,
            },
        },
        "scenario_content": {
            "title": title,
            "narrative": narrative,
            "timeline": {
                "phases": timeline,
            },
        },
        "generation_parameters": params,
    }

    return save_scenario(
        scenario=scenario,
        parameters=params,
        generation_method="evidence_based",
    )


# ============================================================
# INITIALIZATION
# ============================================================

if __name__ == "__main__":

    init_db()

    print("OASIOS database initialized.")

    print(f"Database location: {DB_PATH}")
