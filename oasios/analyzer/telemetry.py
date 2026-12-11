# oasios/analyzer/telemetry.py
"""
Unified analytical telemetry engine for OASIOS Observatory.
Aggregates scenario parameters, 3-stage validation audits, deterministic regime tags,
weak-signal intelligence, thematic trend extraction, and historical calibration metrics.
"""

from __future__ import annotations

import glob
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from oasios.analyzer.linkage import get_signal_alignment_score
from oasios.analyzer.probabilistic_risk_assessor import calculate_emergence_probability
from oasios.common.db import PRECURSOR_DB_PATH, SCENARIO_DB_PATH

BAND_MAP = {
    "none": 0.05,
    "minimal": 0.15,
    "very low": 0.15,
    "very_low": 0.15,
    "low": 0.28,
    "partial": 0.50,
    "moderate": 0.52,
    "medium": 0.55,
    "conditional": 0.55,
    "high": 0.78,
    "very high": 0.92,
    "very_high": 0.92,
    "full": 0.95,
    "robust": 0.85,
    "effective": 0.80,
    "fragile": 0.22,
    "weak": 0.25,
}

THEMATIC_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Autonomous Agents & Tool Use": (
        "agent",
        "agentic",
        "autonomous",
        "tool",
        "workflow",
    ),
    "AI Safety & Alignment": (
        "safety",
        "alignment",
        "oversight",
        "constitutional",
        "corrigib",
        "backdoor",
    ),
    "Compute & Hardware Scaling": (
        "compute",
        "gpu",
        "tpu",
        "nvidia",
        "cluster",
        "chip",
        "hardware",
        "energy",
        "grid",
    ),
    "Governance & Policy": (
        "governance",
        "policy",
        "regulat",
        "licensing",
        "eu ai",
        "treaty",
        "compliance",
    ),
    "Capability Benchmarks & Research": (
        "benchmark",
        "reasoning",
        "rl",
        "distillation",
        "model",
        "llm",
        "transformer",
    ),
    "Economic & Labor Impact": (
        "economic",
        "labor",
        "productivity",
        "commerce",
        "payments",
        "automation",
    ),
    "Geopolitics & Security": (
        "geopolit",
        "security",
        "quantum",
        "crypto",
        "nsa",
        "sovereign",
        "export",
    ),
}

ONTOLOGY_DIMENSIONS = [
    ("agency_level", "Agency Level"),
    ("autonomy_degree", "Autonomy Degree"),
    ("alignment_score", "Alignment Maturity"),
    ("deceptiveness", "Deception Risk"),
    ("opacity", "Architectural Opacity"),
    ("oversight_effectiveness", "Oversight Enforcement"),
    ("substrate_resilience", "Substrate Resilience"),
    ("plausibility_index", "Plausibility Index"),
]


def _safe_json(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _to_float(val: Any, default: float = 0.5) -> float:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return max(0.0, min(1.0, float(val)))
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in BAND_MAP:
            return BAND_MAP[cleaned]
        try:
            return max(0.0, min(1.0, float(cleaned)))
        except ValueError:
            return default
    return default


def _classify_signal_domain(title: str, source: str, vec: Dict[str, Any]) -> str:
    text = f"{title} {source}".lower()
    if any(
        k in text for k in ("safety", "alignment", "oversight", "backdoor", "unlearn")
    ):
        return "alignment_and_safety"
    if any(
        k in text for k in ("governance", "policy", "licensing", "regulat", "eu ai")
    ):
        return "governance_and_policy"
    if any(
        k in text
        for k in ("gpu", "tpu", "nvidia", "compute", "cluster", "chip", "energy")
    ):
        return "compute_and_hardware"
    if any(k in text for k in ("security", "crypto", "nsa", "geopolit")):
        return "geopolitics_and_security"
    if any(k in text for k in ("economic", "labor", "commerce", "productivity")):
        return "economic_and_labor"
    if _to_float(vec.get("agentic_behavior", 0.0), 0.0) >= 0.4 or any(
        k in text for k in ("agent", "benchmark", "reasoning", "llm", "model")
    ):
        return "ai_capability"
    return "general_weak_signal"


def _derive_regime_tags(metrics: Dict[str, float], sjson: Dict[str, Any]) -> List[str]:
    tags: List[str] = []
    dyn = str(sjson.get("origin", {}).get("development_dynamics", "")).lower()
    if dyn == "emergent" or metrics["autonomy_degree"] >= 0.72:
        tags.append("fast_takeoff_regime")
    else:
        tags.append("gradual_transition_regime")

    if metrics["alignment_score"] >= 0.65 and metrics["deceptiveness"] <= 0.35:
        tags.append("high_alignment_assurance")
    elif metrics["alignment_score"] < 0.45 or metrics["deceptiveness"] >= 0.55:
        tags.append("acute_alignment_vulnerability")

    arch = str(sjson.get("architecture", {}).get("paradigm", "")).lower()
    if arch in ("monolithic", "centralized", "hybrid"):
        tags.append("concentrated_compute_power")
    else:
        tags.append("diffused_capability_ecosystem")

    if metrics["oversight_effectiveness"] >= 0.65:
        tags.append("coordinated_oversight_regime")
    elif metrics["oversight_effectiveness"] < 0.45:
        tags.append("uncoordinated_regulatory_landscape")
    return tags


def _validate_scenario_3stage(sjson: Dict[str, Any]) -> Dict[str, bool]:
    """Run structural, semantic, and consistency validation checks."""
    content = sjson.get("scenario_content", {})
    has_title = bool(sjson.get("title") or content.get("title"))
    has_narrative = bool(content.get("narrative"))
    has_core = isinstance(sjson.get("core_capabilities"), dict)
    structural = has_title and has_narrative and has_core

    timeline = content.get("timeline", {})
    phases = timeline.get("phases", []) if isinstance(timeline, dict) else []
    semantic = structural and (
        len(phases) >= 1 or len(str(content.get("narrative", ""))) >= 80
    )

    core = sjson.get("core_capabilities", {})
    align = _to_float(core.get("alignment_score", 0.5), 0.5)
    decep = _to_float(
        sjson.get("goals_and_behavior", {}).get("deceptiveness", 0.3), 0.3
    )
    consistency = structural and not (align > 0.9 and decep > 0.85)
    return {
        "structural": structural,
        "semantic": semantic,
        "consistency": consistency,
    }


def _extract_signal_title(payload_raw: Any, source: str) -> str:
    payload = _safe_json(payload_raw)
    for key in ("title", "name", "full_name", "repo_name", "headline", "id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:140]
    return f"{source} signal"


def collect_observatory_telemetry(
    scenario_db: Optional[Path] = None,
    precursor_db: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Collect comprehensive analytical telemetry across scenarios and precursor signals."""
    s_db = Path(scenario_db) if scenario_db else SCENARIO_DB_PATH
    p_db = Path(precursor_db) if precursor_db else PRECURSOR_DB_PATH
    r_dir = (
        Path(reports_dir)
        if reports_dir
        else Path(__file__).resolve().parents[2] / "reports"
    )

    # ── 1. Load & analyze scenarios ────────────────────────────────────
    scenarios: List[Dict[str, Any]] = []
    if s_db.exists():
        with sqlite3.connect(s_db) as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.generation_method, s.created_at, s.scenario_json,
                       sp.parameters_json, se.plausibility_index
                FROM scenarios s
                LEFT JOIN scenario_parameters sp ON sp.scenario_id = s.id
                LEFT JOIN scenario_evaluations se ON se.scenario_id = s.id
                ORDER BY datetime(s.created_at) DESC
                """
            ).fetchall()

        for sid, title, method, created_at, raw_json, raw_params, db_pi in rows:
            sjson = _safe_json(raw_json)
            params = _safe_json(raw_params)
            core = sjson.get("core_capabilities", {})
            goals = sjson.get("goals_and_behavior", {})
            oversight = sjson.get("oversight_structure", {})
            substrate = sjson.get("substrate", {})
            qa = sjson.get("quantitative_assessment", {})
            prob_block = qa.get("probability", {}) if isinstance(qa, dict) else {}

            metrics = {
                "agency_level": _to_float(
                    core.get("agency_level", params.get("agency_level", 0.5)), 0.5
                ),
                "autonomy_degree": _to_float(
                    core.get("autonomy_degree", params.get("autonomy_degree", 0.5)), 0.5
                ),
                "alignment_score": _to_float(
                    core.get("alignment_score", params.get("alignment_score", 0.5)), 0.5
                ),
                "deceptiveness": _to_float(
                    goals.get("deceptiveness", params.get("deceptiveness", 0.3)), 0.3
                ),
                "opacity": _to_float(
                    goals.get("opacity", params.get("opacity", 0.4)), 0.4
                ),
                "oversight_effectiveness": _to_float(
                    oversight.get(
                        "effectiveness", params.get("oversight_effectiveness", 0.5)
                    ),
                    0.5,
                ),
                "substrate_resilience": _to_float(
                    substrate.get(
                        "resilience", params.get("substrate_resilience", 0.5)
                    ),
                    0.5,
                ),
            }
            pi = (
                db_pi
                if isinstance(db_pi, (int, float))
                else get_signal_alignment_score(sid, metrics, db_path=p_db)
            )
            metrics["plausibility_index"] = max(0.0, min(1.0, float(pi)))

            ep = prob_block.get("emergence_probability")
            if isinstance(ep, (int, float)):
                metrics["emergence_probability"] = float(ep)
            else:
                metrics["emergence_probability"] = calculate_emergence_probability(
                    metrics, 0.45
                )

            checks = _validate_scenario_3stage(sjson)
            validated = all(checks.values())
            regime_tags = _derive_regime_tags(metrics, sjson)

            method_norm = str(method or "speculative")
            group_bucket = (
                "evidence_ga"
                if method_norm in ("evidence_based", "genetic_algorithm", "multi_asi")
                else "speculative"
            )

            scenarios.append(
                {
                    "id": sid,
                    "title": title or sjson.get("title") or "Untitled Scenario",
                    "method": method_norm,
                    "bucket": group_bucket,
                    "created_at": str(created_at or "")[:19],
                    "metrics": metrics,
                    "checks": checks,
                    "validated": validated,
                    "regime_tags": regime_tags,
                    "scenario_json": sjson,
                    "parameters": params,
                }
            )

    # ── 2. Load & analyze precursor weak signals ───────────────────────
    signals: List[Dict[str, Any]] = []
    provenance_count = 0
    anomaly_count = 0
    group_count = 0
    anomaly_severities: Counter = Counter()

    if p_db.exists():
        with sqlite3.connect(p_db) as conn:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "provenance_records" in tables:
                provenance_count = conn.execute(
                    "SELECT COUNT(*) FROM provenance_records"
                ).fetchone()[0]
            if "anomalies" in tables:
                anomaly_count = conn.execute(
                    "SELECT COUNT(*) FROM anomalies"
                ).fetchone()[0]
                for (sev,) in conn.execute("SELECT severity FROM anomalies").fetchall():
                    anomaly_severities[str(sev)] += 1
            if "anomaly_groups" in tables:
                group_count = conn.execute(
                    "SELECT COUNT(*) FROM anomaly_groups"
                ).fetchone()[0]

            if "raw_events" in tables:
                ev_rows = conn.execute(
                    """
                    SELECT r.event_id, r.collected_at, r.source_system, r.raw_payload,
                           ef.feature_value, ef.feature_vector
                    FROM raw_events r
                    LEFT JOIN extracted_features ef ON ef.event_id = r.event_id
                    ORDER BY datetime(r.collected_at) DESC
                    """
                ).fetchall()

                for (
                    eid,
                    collected_at,
                    source,
                    raw_payload,
                    feat_val,
                    raw_vec,
                ) in ev_rows:
                    vec = _safe_json(raw_vec)
                    title = _extract_signal_title(raw_payload, source or "unknown")
                    domain = _classify_signal_domain(title, source or "", vec)
                    # Relevance from extracted ontological vector
                    vec_vals = [_to_float(v, 0.0) for v in vec.values()] if vec else []
                    rel = (
                        min(
                            0.98,
                            round(
                                sum(vec_vals) / max(1, len(vec_vals)) * 1.35 + 0.12, 3
                            ),
                        )
                        if vec_vals
                        else 0.25
                    )
                    conf = min(
                        0.95,
                        round(0.35 + (0.1 * len([v for v in vec_vals if v > 0.1])), 3),
                    )
                    signals.append(
                        {
                            "event_id": eid,
                            "title": title,
                            "source": source or "unknown",
                            "classification": domain,
                            "relevance": rel,
                            "confidence": conf,
                            "collected_at": str(collected_at or "")[:10],
                            "vector": vec,
                        }
                    )

    signals.sort(key=lambda s: (s["relevance"], s["confidence"]), reverse=True)

    # ── 3. Domain & Thematic Aggregation ───────────────────────────────
    domain_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sig in signals:
        domain_buckets[sig["classification"]].append(sig)

    domain_summary: List[Dict[str, Any]] = []
    total_sig = max(1, len(signals))
    for dom, items in sorted(
        domain_buckets.items(), key=lambda kv: len(kv[1]), reverse=True
    ):
        domain_summary.append(
            {
                "domain": dom,
                "count": len(items),
                "share_pct": round(100.0 * len(items) / total_sig, 1),
                "mean_relevance": round(
                    sum(x["relevance"] for x in items) / len(items), 3
                ),
                "mean_confidence": round(
                    sum(x["confidence"] for x in items) / len(items), 3
                ),
            }
        )

    thematic_trends: List[Dict[str, Any]] = []
    for theme, kws in THEMATIC_KEYWORDS.items():
        matched = [s for s in signals if any(kw in s["title"].lower() for kw in kws)]
        if matched:
            contribs = ", ".join(sorted({s["classification"] for s in matched})[:4])
            thematic_trends.append(
                {
                    "theme": theme,
                    "count": len(matched),
                    "share_pct": round(100.0 * len(matched) / total_sig, 1),
                    "mean_relevance": round(
                        sum(s["relevance"] for s in matched) / len(matched), 3
                    ),
                    "classifications": contribs,
                }
            )
    thematic_trends.sort(key=lambda t: t["count"], reverse=True)

    # ── 4. Speculative vs Evidence/GA Comparative Stats ────────────────
    spec_list = [s for s in scenarios if s["bucket"] == "speculative"]
    evid_list = [s for s in scenarios if s["bucket"] == "evidence_ga"]

    dim_stats: List[Dict[str, Any]] = []
    for key, label in ONTOLOGY_DIMENSIONS:
        s_vals = [s["metrics"][key] for s in spec_list]
        e_vals = [s["metrics"][key] for s in evid_list]
        dim_stats.append(
            {
                "key": key,
                "label": label,
                "spec_mean": round(sum(s_vals) / len(s_vals), 3) if s_vals else 0.0,
                "spec_min": round(min(s_vals), 2) if s_vals else 0.0,
                "spec_max": round(max(s_vals), 2) if s_vals else 0.0,
                "evid_mean": round(sum(e_vals) / len(e_vals), 3) if e_vals else 0.0,
                "evid_min": round(min(e_vals), 2) if e_vals else 0.0,
                "evid_max": round(max(e_vals), 2) if e_vals else 0.0,
            }
        )

    # ── 5. Regime Distribution ─────────────────────────────────────────
    regime_counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"speculative": 0, "evidence_ga": 0}
    )
    for sc in scenarios:
        for tag in sc["regime_tags"]:
            regime_counts[tag][sc["bucket"]] += 1

    regime_summary = [
        {
            "tag": tag,
            "speculative": counts["speculative"],
            "evidence_ga": counts["evidence_ga"],
            "total": counts["speculative"] + counts["evidence_ga"],
        }
        for tag, counts in sorted(
            regime_counts.items(),
            key=lambda kv: kv[1]["speculative"] + kv[1]["evidence_ga"],
            reverse=True,
        )
    ]

    # ── 6. 3-Stage Validation Audit & Historical Calibration ───────────
    stage_summary = []
    total_scen = len(scenarios)
    for stage in ("structural", "semantic", "consistency"):
        passed = sum(1 for sc in scenarios if sc["checks"][stage])
        rate = round(100.0 * passed / total_scen, 1) if total_scen else 0.0
        stage_summary.append(
            {
                "stage": stage,
                "checks": total_scen,
                "passed": passed,
                "pass_rate": rate,
                "errors": total_scen - passed,
            }
        )

    calibrations: List[Dict[str, Any]] = []
    if r_dir.exists():
        for fp in sorted(
            glob.glob(str(r_dir / "validation_calibration_*.json")), reverse=True
        )[:10]:
            try:
                cdata = json.loads(Path(fp).read_text(encoding="utf-8"))
                calibrations.append(
                    {
                        "file": Path(fp).name,
                        "model": cdata.get("model", "unknown"),
                        "mode": cdata.get("mode", "real-ollama"),
                        "total": cdata.get("total", 0),
                        "first_pass": cdata.get("first_pass_rate", 0.0),
                        "latency": cdata.get("mean_latency_s", 0.0),
                        "llm_calls": cdata.get("repair_llm_calls", 0),
                    }
                )
            except (OSError, json.JSONDecodeError):
                continue

    validated_count = sum(1 for s in scenarios if s["validated"])
    methods_present = sorted({s["method"] for s in scenarios})

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generated_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "kpis": {
            "methods_count": len(methods_present),
            "total_scenarios": total_scen,
            "validated_scenarios": validated_count,
            "pass_rate_pct": (
                round(100.0 * validated_count / total_scen, 1) if total_scen else 0.0
            ),
            "weak_signals": len(signals),
            "provenance_links": provenance_count,
            "distinct_regimes": len(regime_summary),
            "anomalies": anomaly_count,
            "anomaly_groups": group_count,
        },
        "scenarios": scenarios,
        "speculative_count": len(spec_list),
        "evidence_ga_count": len(evid_list),
        "signals": signals,
        "domain_summary": domain_summary,
        "thematic_trends": thematic_trends,
        "dim_stats": dim_stats,
        "regime_summary": regime_summary,
        "stage_summary": stage_summary,
        "calibrations": calibrations,
        "anomaly_severities": dict(anomaly_severities),
    }
