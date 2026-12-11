#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# oasios/cli.py
"""
Unified CLI interface for OASIOS Observatory.

Usage:
    oasios --help
    oasios status
    oasios list
    oasios generate -n 1
    oasios ev-generate -n 1
    oasios evolve -g 3 -p 10
    oasios multi-generate -n 3
    oasios dashboard
"""

import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

from oasios.common.db import PRECURSOR_DB_PATH, SCENARIO_DB_PATH
from oasios.common.storage import get_scenarios, init_db
from oasios.tracker.cli_t import app as tracker_app

app = typer.Typer(
    name="oasios",
    help="OASIOS Observatory – Unified interface for ASI scenario generation, analysis, and tracking.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(
    tracker_app,
    name="tracker",
    help="Run precursor signal tracking and emergence pattern analysis.",
)


@app.command()
def status() -> None:
    """Show database status, scenario counts, and precursor counts."""
    init_db()
    typer.echo(
        f"Scenarios DB:  {SCENARIO_DB_PATH} ({'exists' if SCENARIO_DB_PATH.exists() else 'missing'})"
    )
    typer.echo(
        f"Precursors DB: {PRECURSOR_DB_PATH} ({'exists' if PRECURSOR_DB_PATH.exists() else 'missing'})"
    )

    if SCENARIO_DB_PATH.exists():
        with sqlite3.connect(SCENARIO_DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT generation_method, COUNT(*) AS cnt
                FROM scenarios
                GROUP BY generation_method
                ORDER BY cnt DESC
                """
            ).fetchall()
            total = sum(r[1] for r in rows)
            typer.echo(f"\nScenarios ({total} total):")
            for method, cnt in rows:
                typer.echo(f"  - {method}: {cnt}")

    if PRECURSOR_DB_PATH.exists():
        with sqlite3.connect(PRECURSOR_DB_PATH) as conn:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "raw_events" in tables:
                ev_cnt = conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]
                typer.echo(f"\nPrecursor raw_events: {ev_cnt}")
            if "anomalies" in tables:
                an_cnt = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
                typer.echo(f"Precursor anomalies:  {an_cnt}")


@app.command(name="list")
def list_scenarios(
    method: Optional[str] = typer.Option(
        None,
        "--method",
        "-m",
        help="Filter by generation_method (e.g. speculative_mini_v1_1.txt, evidence_based, genetic_algorithm).",
    ),
    limit: int = typer.Option(
        10, "--limit", "-l", min=1, help="Maximum scenarios to display."
    ),
) -> None:
    """List saved ASI scenarios."""
    rows = get_scenarios(generation_method=method, limit=limit)
    if not rows:
        typer.echo("No scenarios found.")
        return

    for item in rows:
        meta = item.get("metadata", {})
        gm = meta.get("generation_method", "unknown")
        created = meta.get("created", "")[:19]
        typer.echo(
            f"[{gm}] {item.get('title', 'Untitled')} ({item.get('id', '')[:8]}) {created}"
        )


@app.command()
def generate(
    n: int = typer.Option(
        1, "--n", "-n", min=1, help="Number of speculative scenarios to generate."
    ),
) -> None:
    """Generate speculative ASI scenarios."""
    from oasios.s_generator.cli_s import generate as s_generate

    s_generate(n=n)


@app.command(name="ev-generate")
def ev_generate(
    n: int = typer.Option(
        1, "--n", "-n", min=1, help="Number of evidence-based scenarios to generate."
    ),
) -> None:
    """Generate evidence-based ASI scenarios."""
    from oasios.ev_generator.cli_ev import generate as ev_gen_cmd

    ev_gen_cmd(n=n)


@app.command()
def evolve(
    generations: int = typer.Option(
        5, "--generations", "-g", min=1, help="Number of GA generations."
    ),
    population: int = typer.Option(
        20, "--population", "-p", min=2, help="Population size per generation."
    ),
    workers: int = typer.Option(
        4, "--workers", "-w", min=1, help="Parallel worker count."
    ),
    no_parallel: bool = typer.Option(
        False,
        "--no-parallel",
        is_flag=True,
        help="Disable parallel offspring generation.",
    ),
) -> None:
    """Evolve scenarios using the Genetic Algorithm."""
    from oasios.ev_generator.evolver_ga import GAEvolver

    ga = GAEvolver(
        population_size=population,
        generations=generations,
        parallel=not no_parallel,
        max_workers=workers,
    )
    ga.evolve()


@app.command(name="multi-generate")
def multi_generate(
    n: int = typer.Option(
        3, "--n", "-n", min=2, max=50, help="Number of ASIs to combine."
    ),
) -> None:
    """Generate a multi-ASI interaction briefing."""
    from oasios.m_generator.core_m import create_multi_asi_scenario

    create_multi_asi_scenario(num_asis=n)


@app.command()
def dashboard(
    viewer: bool = typer.Option(
        False,
        "--viewer",
        help="Launch the detailed scenario database viewer instead of the summary dashboard.",
    ),
) -> None:
    """Launch the Streamlit web dashboard."""
    dash_dir = Path(__file__).resolve().parent / "dashboard"
    target = dash_dir / ("asi_scenario_viewer.py" if viewer else "dashboard.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(target)], check=False)


@app.command()
def report(
    precursor: bool = typer.Option(
        False,
        "--precursor",
        help="Also generate the precursor emergence PDF report.",
    ),
) -> None:
    """Generate the OASIOS Observatory analytical dossier PDF (ASI_Report.pdf)."""
    from report_generators.generate_report_v3 import main as gen_main

    gen_main()
    if precursor:
        from oasios.tracker.precursor_report_t import create_pdf_report

        create_pdf_report()


@app.command(name="risk-assess")
def risk_assess() -> None:
    """Recalculate emergence probabilities across all scenarios using live precursor intensity."""
    from oasios.analyzer.probabilistic_risk_assessor import run_probabilistic_assessment

    updated = run_probabilistic_assessment()
    typer.echo(f"Probabilistic risk assessment complete: {updated} scenarios updated.")


if __name__ == "__main__":
    app()
