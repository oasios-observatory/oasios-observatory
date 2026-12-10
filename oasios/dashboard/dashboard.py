# oasios/dashboard/dashboard.py
from datetime import datetime
import json
import re
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import streamlit as st

from oasios.common.db import PRECURSOR_DB_PATH, SCENARIO_DB_PATH

try:
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import plotly.express as px

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

CLUSTERING_AVAILABLE = SKLEARN_AVAILABLE and PLOTLY_AVAILABLE
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(value: str) -> str:
    return _ANSI_RE.sub("", value)


st.set_page_config(page_title="OASIOS Observatory", layout="wide")
st.title("OASIOS Observatory")
st.caption(
    "Open Artificial Superintelligence Scenario Observatory — "
    "Interactive Control Center & Foresight Explorer"
)
st.markdown(f"**Last refresh:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC")


def _run_cmd(cmd: list[str], label: str, timeout: int = 1200) -> None:
    """Run a command in PROJECT_ROOT and store its output in session_state."""
    with st.spinner(f"Running: {label}..."):
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            rc = proc.returncode
            output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        except subprocess.TimeoutExpired as exc:
            rc = 124
            out = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            output = f"Command timed out after {timeout}s.\n{out}\n{err}"
    st.session_state["last_cmd_label"] = label
    st.session_state["last_cmd_rc"] = rc
    st.session_state["last_cmd_out"] = _strip_ansi(output).strip() or "(no output)"
    st.cache_data.clear()


def _run_cli(args: list[str], label: str, timeout: int = 1200) -> None:
    _run_cmd([sys.executable, "-m", "oasios.cli", *args], label=label, timeout=timeout)


def _run_python(code: str, label: str, timeout: int = 1200) -> None:
    _run_cmd([sys.executable, "-c", code], label=label, timeout=timeout)


@st.cache_data(ttl=60, show_spinner="Loading scenarios...")
def load_scenarios() -> pd.DataFrame:
    if not SCENARIO_DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(SCENARIO_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, title, generation_method, scenario_json, created_at FROM scenarios"
        ).fetchall()

    scenarios = []
    for r in rows:
        try:
            data = json.loads(r["scenario_json"] or "{}")
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}

        qa = data.get("quantitative_assessment") or {}
        prob_block = qa.get("probability") or {}
        raw_prob = prob_block.get("emergence_probability")
        try:
            prob = float(raw_prob) if raw_prob is not None else 0.04
        except (TypeError, ValueError):
            prob = 0.04

        trend = str(prob_block.get("trend") or "stable").lower()
        title = str(data.get("title") or r["title"] or "Untitled Scenario")
        content = data.get("scenario_content") or {}
        narrative = _strip_ansi(str(content.get("narrative") or ""))[:1200].strip()
        origin_block = data.get("origin") or {}
        origin = str(origin_block.get("initial_origin") or "unknown").capitalize()
        caps = data.get("core_capabilities") or {}
        autonomy = str(caps.get("autonomy_degree") or "unknown").capitalize()
        risk_block = (qa.get("risk_assessment") or {}).get("existential") or {}
        try:
            risk = int(risk_block.get("score") or 0)
        except (TypeError, ValueError):
            risk = 0

        scenarios.append(
            {
                "id": r["id"],
                "title": title,
                "method": r["generation_method"] or "unknown",
                "created_at": r["created_at"] or "",
                "probability": prob,
                "trend": trend,
                "narrative": narrative or "No narrative.",
                "origin": origin,
                "autonomy": autonomy,
                "risk": risk,
            }
        )
    return pd.DataFrame(scenarios)


@st.cache_data(ttl=60)
def load_precursor_patterns() -> list[dict]:
    if not PRECURSOR_DB_PATH.exists():
        return []
    with sqlite3.connect(PRECURSOR_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "anomaly_groups" not in tables:
            return []
        rows = conn.execute(
            """
            SELECT group_id, primary_type, description,
                   emergence_index_epsilon, coherence_kappa, cross_domain_span_xi,
                   creation_time
            FROM anomaly_groups
            ORDER BY emergence_index_epsilon DESC
            LIMIT 25
            """
        ).fetchall()
        return [dict(r) for r in rows]


# ───────────────────── Sidebar Quick Actions ─────────────────────
st.sidebar.header("Quick Actions")
if st.sidebar.button("Refresh Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

if st.sidebar.button("System Status (oasios status)", use_container_width=True):
    _run_cli(["status"], "oasios status")

if st.sidebar.button("Tracker Sweep (oasios tracker sweep)", use_container_width=True):
    _run_cli(["tracker", "sweep"], "oasios tracker sweep")

# Command output console (always visible when a command has run)
if "last_cmd_out" in st.session_state:
    rc = st.session_state.get("last_cmd_rc", 0)
    cmd_label = st.session_state.get("last_cmd_label", "command")
    status_badge = "Success" if rc == 0 else f"Exit {rc}"
    with st.expander(f"Console Output — {cmd_label} ({status_badge})", expanded=True):
        st.code(st.session_state["last_cmd_out"], language="text")

# ───────────────────── Main Interactive Tabs ─────────────────────
tab_explore, tab_gen, tab_tracker, tab_reports = st.tabs(
    [
        "Scenarios & Map",
        "Generators & Evolution",
        "Tracker & Patterns",
        "Reports & CLI",
    ]
)

df = load_scenarios()
patterns = load_precursor_patterns()

# ── TAB 1: SCENARIOS & MAP ──────────────────────────────────────
with tab_explore:
    if df.empty:
        st.warning(
            "No scenarios found yet. Use the **Generators & Evolution** tab to generate scenarios."
        )
    else:
        st.sidebar.header("Scenario Filters")
        sort_by = st.sidebar.selectbox(
            "Sort By",
            options=["Newest First", "Highest Probability", "Highest X-Risk"],
            index=0,
        )
        if sort_by == "Newest First":
            df_sorted = df.sort_values("created_at", ascending=False).reset_index(
                drop=True
            )
        elif sort_by == "Highest X-Risk":
            df_sorted = df.sort_values("risk", ascending=False).reset_index(drop=True)
        else:
            df_sorted = df.sort_values("probability", ascending=False).reset_index(
                drop=True
            )

        search_q = st.sidebar.text_input("Search title or narrative", "")
        min_prob = st.sidebar.slider("Min Probability", 0.0, 1.0, 0.0, 0.01)
        method_opts = sorted(df_sorted["method"].unique())
        method_filter = st.sidebar.multiselect(
            "Generation Method", options=method_opts, default=method_opts
        )
        origin_opts = sorted(df_sorted["origin"].unique())
        origin_filter = st.sidebar.multiselect(
            "Origin", options=origin_opts, default=origin_opts
        )
        trend_opts = sorted(df_sorted["trend"].unique())
        trend_filter = st.sidebar.multiselect(
            "Trend",
            options=trend_opts,
            default=trend_opts,
        )
        max_shown = st.sidebar.slider("Max Scenarios Shown", 10, 200, 50, 10)

        filtered = df_sorted[
            (df_sorted["probability"] >= min_prob)
            & (df_sorted["method"].isin(method_filter))
            & (df_sorted["origin"].isin(origin_filter))
            & (df_sorted["trend"].isin(trend_filter))
        ].copy()
        if search_q.strip():
            q = search_q.strip().lower()
            filtered = filtered[
                filtered["title"].str.lower().str.contains(q, na=False)
                | filtered["narrative"].str.lower().str.contains(q, na=False)
            ]

        trend_styles = {
            "increasing": ("Increasing", "#ff4757"),
            "rising": ("Rising", "#ff6b6b"),
            "decreasing": ("Decreasing", "#2ed573"),
            "undetermined": ("Undetermined", "#ffa502"),
            "stable": ("Stable", "#636e72"),
        }

        col1, col2 = st.columns([2.2, 1])
        with col1:
            shown_df = filtered.head(max_shown)
            st.subheader(
                f"Scenarios — {len(shown_df)} shown ({len(filtered)} matching of {len(df_sorted)} total)"
            )
            for _, row in shown_df.iterrows():
                badge, color = trend_styles.get(
                    row["trend"], (row["trend"].capitalize(), "#636e72")
                )

                st.markdown(
                    f"### {row['title']}\n"
                    f"**{row['probability']:.1%}** • `{row['method']}` • "
                    f"<span style='color:{color};font-weight:bold'>{badge}</span>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"ID: `{row['id'][:8]}` • Origin: {row['origin']} • "
                    f"Autonomy: {row['autonomy']} • X-Risk: {row['risk']}/10"
                )
                with st.expander("Narrative", expanded=False):
                    st.write(row["narrative"])
                st.divider()

        with col2:
            st.subheader("Top Emergence Patterns")
            if patterns:
                for p in patterns[:8]:
                    st.write(f"• **{p['primary_type']}** (`{p['group_id'][:8]}`)")
                    st.caption(
                        f"ε={p['emergence_index_epsilon']:.3f} • "
                        f"κ={p['coherence_kappa']:.3f} • "
                        f"ξ={p['cross_domain_span_xi']:.3f}"
                    )
                    if p.get("description"):
                        st.caption(p["description"][:140])
            else:
                st.info("No emergence patterns yet. Run a Tracker Sweep.")

        st.markdown("---")
        st.subheader("Scenario Space — Semantic Similarity Map")
        if not CLUSTERING_AVAILABLE:
            st.info(
                "Install `scikit-learn` and `plotly` to enable the semantic similarity map."
            )
        elif len(filtered) < 2:
            st.info(
                "Need at least 2 matching scenarios to render the semantic similarity map."
            )
        else:

            @st.cache_data(ttl=300)
            def compute_coords(texts: list[str]) -> tuple[list[float], list[float]]:
                vectorizer = TfidfVectorizer(
                    stop_words="english", max_features=5000, ngram_range=(1, 2)
                )
                X = vectorizer.fit_transform(texts)
                pca = PCA(n_components=2, random_state=42)
                coords = pca.fit_transform(X.toarray())
                return coords[:, 0].tolist(), coords[:, 1].tolist()

            xs, ys = compute_coords(filtered["narrative"].fillna("").tolist())
            cluster_df = pd.DataFrame(
                {
                    "x": xs,
                    "y": ys,
                    "title": filtered["title"].tolist(),
                    "method": filtered["method"].tolist(),
                    "probability": filtered["probability"].tolist(),
                    "trend": filtered["trend"].tolist(),
                    "origin": filtered["origin"].tolist(),
                    "risk": filtered["risk"].tolist(),
                }
            )
            fig = px.scatter(
                cluster_df,
                x="x",
                y="y",
                size=np.clip(cluster_df["probability"] * 180, 15, 150),
                color="trend",
                hover_name="title",
                hover_data={
                    "method": True,
                    "origin": True,
                    "probability": ":.1%",
                    "risk": True,
                    "x": False,
                    "y": False,
                },
                color_discrete_map={
                    "increasing": "#ff4757",
                    "rising": "#ff6b6b",
                    "stable": "#8c8c8c",
                    "undetermined": "#ffa502",
                    "decreasing": "#2ed573",
                },
                title="ASI Scenario Space<br><sup>Size = Probability • Color = Trend</sup>",
            )
            fig.update_traces(marker=dict(line=dict(width=1.2, color="black")))
            fig.update_layout(height=700)
            st.plotly_chart(fig, use_container_width=True)

# ── TAB 2: GENERATORS & EVOLUTION ───────────────────────────────
with tab_gen:
    st.subheader("Scenario Generation & Genetic Evolution")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Speculative Generator (`oasios generate`)")
        s_n = st.number_input("Count (speculative)", min_value=1, max_value=20, value=1)
        if st.button("Run Speculative Generator", use_container_width=True):
            _run_cli(
                ["generate", "-n", str(int(s_n))], f"oasios generate -n {int(s_n)}"
            )

        st.markdown("#### Evidence-Based Generator (`oasios ev-generate`)")
        ev_n = st.number_input(
            "Count (evidence-based)", min_value=1, max_value=20, value=1
        )
        if st.button("Run Evidence-Based Generator", use_container_width=True):
            _run_cli(
                ["ev-generate", "-n", str(int(ev_n))],
                f"oasios ev-generate -n {int(ev_n)}",
            )

        st.markdown("#### Multi-ASI Briefing (`oasios multi-generate`)")
        m_n = st.number_input("Number of ASIs", min_value=2, max_value=20, value=3)
        if st.button("Generate Multi-ASI Briefing", use_container_width=True):
            _run_cli(
                ["multi-generate", "-n", str(int(m_n))],
                f"oasios multi-generate -n {int(m_n)}",
            )

    with c2:
        st.markdown("#### Genetic Algorithm Evolution (`oasios evolve`)")
        ga_g = st.number_input("Generations", min_value=1, max_value=50, value=2)
        ga_p = st.number_input("Population size", min_value=2, max_value=100, value=10)
        ga_w = st.number_input("Workers", min_value=1, max_value=16, value=2)
        ga_no_parallel = st.checkbox(
            "Disable parallel execution (--no-parallel)", value=True
        )
        if st.button("Run GA Evolution", use_container_width=True):
            args = [
                "evolve",
                "-g",
                str(int(ga_g)),
                "-p",
                str(int(ga_p)),
                "-w",
                str(int(ga_w)),
            ]
            if ga_no_parallel:
                args.append("--no-parallel")
            _run_cli(args, "oasios " + " ".join(args))

        st.markdown("#### Analyzer GA & Risk Assessment")
        an_g = st.number_input(
            "Analyzer generations", min_value=1, max_value=20, value=1
        )
        an_c = st.number_input("Children per cycle", min_value=1, max_value=50, value=4)
        an_m = st.slider("Mutation rate", 0.0, 1.0, 0.08, 0.01)
        if st.button("Run Analyzer GA (cli_analyzer)", use_container_width=True):
            _run_cmd(
                [
                    sys.executable,
                    "-m",
                    "oasios.analyzer.cli_analyzer",
                    "-g",
                    str(int(an_g)),
                    "-c",
                    str(int(an_c)),
                    "-m",
                    str(an_m),
                ],
                "python -m oasios.analyzer.cli_analyzer",
            )

        if st.button("Run Probabilistic Risk Assessment", use_container_width=True):
            _run_python(
                "from oasios.analyzer.probabilistic_risk_assessor import run_probabilistic_assessment; "
                "run_probabilistic_assessment()",
                "probabilistic_risk_assessor",
            )

# ── TAB 3: TRACKER & PATTERNS ───────────────────────────────────
with tab_tracker:
    st.subheader("Precursor Signal Tracker (`oasios tracker`)")
    tc1, tc2 = st.columns([1, 2])

    with tc1:
        if st.button("Run Full Sweep (tracker sweep)", use_container_width=True):
            _run_cli(["tracker", "sweep"], "oasios tracker sweep")

        top_k = st.number_input("Top-K patterns", min_value=1, max_value=100, value=5)
        if st.button("List Patterns (tracker list-patterns)", use_container_width=True):
            _run_cli(
                ["tracker", "list-patterns", "-k", str(int(top_k))],
                f"oasios tracker list-patterns -k {int(top_k)}",
            )

        if patterns:
            group_ids = [p["group_id"] for p in patterns]
            selected_gid = st.selectbox("Select Anomaly Group ID", options=group_ids)
            if st.button(
                "Generate Scenario Seed (tracker scenario)", use_container_width=True
            ):
                _run_cli(
                    ["tracker", "scenario", selected_gid],
                    f"oasios tracker scenario {selected_gid}",
                )
            if st.button(
                "Generate Policy Report (tracker report)", use_container_width=True
            ):
                _run_cli(
                    ["tracker", "report", selected_gid],
                    f"oasios tracker report {selected_gid}",
                )
        else:
            st.info("No anomaly groups found yet. Run a Tracker Sweep first.")

    with tc2:
        st.markdown("#### Stored Anomaly Groups")
        if patterns:
            st.dataframe(pd.DataFrame(patterns), use_container_width=True)
        else:
            st.write("No anomaly groups in `data/asi_precursors.db`.")

# ── TAB 4: REPORTS & CLI ────────────────────────────────────────
with tab_reports:
    st.subheader("Reports, Listing & System Diagnostics")
    rc1, rc2 = st.columns(2)

    with rc1:
        st.markdown("#### Database & Listing Commands")
        if st.button("Run System Status (`oasios status`)", use_container_width=True):
            _run_cli(["status"], "oasios status")

        list_method = st.selectbox(
            "Filter method (`oasios list`)",
            options=[
                "(all)",
                "speculative",
                "speculative_mini_v1_1.txt",
                "evidence_based",
                "genetic_algorithm",
            ],
        )
        list_limit = st.number_input("Limit", min_value=1, max_value=100, value=20)
        if st.button("List Scenarios (`oasios list`)", use_container_width=True):
            args = ["list", "--limit", str(int(list_limit))]
            if list_method != "(all)":
                args.extend(["--method", list_method])
            _run_cli(args, "oasios " + " ".join(args))

        if st.button(
            "List Multi-ASI Briefings (`cli_m list`)", use_container_width=True
        ):
            _run_cmd(
                [sys.executable, "-m", "oasios.m_generator.cli_m", "list"],
                "python -m oasios.m_generator.cli_m list",
            )

    with rc2:
        st.markdown("#### PDF Report Generators")
        if st.button(
            "Generate ASI Scenario PDF (`ASI_Report.pdf`)", use_container_width=True
        ):
            _run_python(
                "from report_generators.generate_report_v3 import main; main()",
                "report_generators.generate_report_v3",
            )

        pdf_path = PROJECT_ROOT / "ASI_Report.pdf"
        if pdf_path.exists():
            st.download_button(
                "Download ASI_Report.pdf",
                data=pdf_path.read_bytes(),
                file_name="ASI_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        if st.button("Generate Precursor PDF Report", use_container_width=True):
            _run_python(
                "from oasios.tracker.precursor_report_t import create_pdf_report; create_pdf_report()",
                "oasios.tracker.precursor_report_t",
            )

st.caption("OASIOS Observatory — Unified Interactive Dashboard")
