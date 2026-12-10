# oasios/m_generator/storage_m.py
from datetime import datetime, timezone

from oasios.common.storage import save_scenario


def save_multi_asi_briefing(scenario: dict) -> str:
    """Save a multi-ASI briefing into the unified scenarios table."""
    now = datetime.now(timezone.utc).isoformat()
    meta = scenario.setdefault("metadata", {})
    meta.setdefault("created", now)
    meta["last_updated"] = now
    meta.setdefault("version", 1)
    meta.setdefault("source", "multi_asi_v3")
    meta["generation_method"] = "evidence_based"
    meta["asi_count"] = len(scenario.get("asis", []))

    return save_scenario(
        scenario=scenario,
        parameters={
            "asi_count": meta["asi_count"],
            "source": meta["source"],
        },
        generation_method="evidence_based",
    )
