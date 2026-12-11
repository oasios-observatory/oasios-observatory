# oasios/tracker/precursor_report_t.py
"""
OASIOS Emergence Observatory Precursor PDF Report Generator.
Uses ReportLab + Matplotlib with the unified OASIOS Observatory styling.
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from report_generators.generate_report_v3 import NumberedCanvas

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "asi_precursors.db"
CHARTS_DIR = BASE_DIR / "charts"

NAVY = colors.HexColor("#78350F")
INDIGO = colors.HexColor("#B45309")
INDIGO_LIGHT = colors.HexColor("#FCD34D")
SLATE_900 = colors.HexColor("#451A03")
SLATE_700 = colors.HexColor("#57534E")
SLATE_500 = colors.HexColor("#78716C")
SLATE_300 = colors.HexColor("#FCD34D")
SLATE_200 = colors.HexColor("#FDE68A")
SLATE_100 = colors.HexColor("#FEF3C7")
SLATE_50 = colors.HexColor("#FFFBEB")


def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def safe_float(x: Any, default: float = 0.0) -> float:
    return float(x) if x is not None and pd.notna(x) else default


def create_pdf_report() -> Path:
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}")
        print("Run: poetry run oasios tracker sweep")
        sys.exit(1)

    conn = connect_db()
    try:
        raw_count = int(
            pd.read_sql_query("SELECT COUNT(*) as c FROM raw_events", conn).iloc[0]["c"]
        )
        group_row = pd.read_sql_query(
            """
            SELECT COUNT(*) as count,
                   AVG(emergence_index_epsilon) as avg_epsilon,
                   AVG(coherence_kappa) as avg_kappa,
                   AVG(cross_domain_span_xi) as avg_xi
            FROM anomaly_groups
            """,
            conn,
        ).iloc[0]
        anomaly_row = pd.read_sql_query(
            "SELECT COUNT(*) as c, AVG(severity) as avg_sev FROM anomalies", conn
        ).iloc[0]
        sources_df = pd.read_sql_query(
            """
            SELECT source_system, COUNT(*) as count
            FROM raw_events
            GROUP BY source_system
            ORDER BY count DESC
            """,
            conn,
        )
        top_groups_df = pd.read_sql_query(
            """
            SELECT group_id, primary_type, description,
                   emergence_index_epsilon as epsilon,
                   coherence_kappa as kappa,
                   cross_domain_span_xi as xi,
                   creation_time
            FROM anomaly_groups
            ORDER BY emergence_index_epsilon DESC
            LIMIT 15
            """,
            conn,
        )
    finally:
        conn.close()

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    src_chart = CHARTS_DIR / "precursor_sources.png"
    if not sources_df.empty:
        df_plot = sources_df.iloc[:10][::-1]
        fig, ax = plt.subplots(figsize=(7.4, 2.8), dpi=200)
        ax.barh(
            df_plot["source_system"], df_plot["count"], height=0.55, color="#D97706"
        )
        ax.set_xlabel("Collected Raw Events", fontsize=8, color="#334155")
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        plt.tight_layout()
        plt.savefig(src_chart, bbox_inches="tight")
        plt.close(fig)

    base = getSampleStyleSheet()
    st_eyebrow = ParagraphStyle(
        "PEyebrow",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        textColor=INDIGO_LIGHT,
    )
    st_title = ParagraphStyle(
        "PTitle",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=colors.white,
        spaceBefore=4,
        spaceAfter=4,
    )
    st_sub = ParagraphStyle(
        "PSub",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        textColor=SLATE_300,
    )
    st_sec_eye = ParagraphStyle(
        "PSecEye",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        textColor=INDIGO,
        spaceBefore=8,
    )
    st_sec = ParagraphStyle(
        "PSec",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=SLATE_900,
        spaceAfter=4,
    )
    st_body = ParagraphStyle(
        "PBody",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=SLATE_700,
    )
    st_th = ParagraphStyle(
        "PTH",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        textColor=SLATE_700,
    )
    st_tc = ParagraphStyle(
        "PTC",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=SLATE_900,
    )
    st_kl = ParagraphStyle(
        "PKL",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        textColor=SLATE_500,
    )
    st_kv = ParagraphStyle(
        "PKV",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=SLATE_900,
    )

    now_dt = datetime.now(timezone.utc)
    ts = now_dt.strftime("%Y-%m-%d_%H-%M-%S")
    output_pdf = DATA_DIR / f"ASI_Precursors_Emergence_Report_{ts}.pdf"
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=letter,
        topMargin=42,
        bottomMargin=46,
        leftMargin=36,
        rightMargin=36,
    )

    story: List[Any] = []
    banner = Table(
        [
            [
                Paragraph(
                    "OASIOS OBSERVATORY  |  PRECURSOR SIGNAL INTELLIGENCE", st_eyebrow
                )
            ],
            [Paragraph("OASIOS Emergence Observatory Precursor Report", st_title)],
            [
                Paragraph(
                    f"Weak-Signal Ingestion, Anomaly Synthesis & Emergence Indices  |  Generated: {now_dt.strftime('%Y-%m-%d %H:%M UTC')}",
                    st_sub,
                )
            ],
        ],
        colWidths=[540],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 14),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    story.append(Paragraph("SECTION 01", st_sec_eye))
    story.append(Paragraph("Precursor Observatory Telemetry", st_sec))
    story.append(HRFlowable(width="100%", thickness=0.8, color=SLATE_200, spaceAfter=8))

    kpis = [
        ("RAW EVENTS", f"{raw_count:,}"),
        ("ANOMALIES", f"{int(anomaly_row['c']):,}"),
        ("PATTERN GROUPS", f"{int(group_row['count']):,}"),
        ("MEAN EPSILON", f"{safe_float(group_row['avg_epsilon'], 0.0):.3f}"),
    ]
    kpi_tbl = Table(
        [[[Paragraph(lbl, st_kl), Paragraph(val, st_kv)] for lbl, val in kpis]],
        colWidths=[132, 132, 132, 132],
    )
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SLATE_50),
                ("BOX", (0, 0), (0, 0), 0.7, SLATE_300),
                ("BOX", (1, 0), (1, 0), 0.7, SLATE_300),
                ("BOX", (2, 0), (2, 0), 0.7, SLATE_300),
                ("BOX", (3, 0), (3, 0), 0.7, SLATE_300),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 10))

    if src_chart.exists():
        story.append(Paragraph("SECTION 02", st_sec_eye))
        story.append(Paragraph("Signal Ingestion by Source System", st_sec))
        story.append(
            HRFlowable(width="100%", thickness=0.8, color=SLATE_200, spaceAfter=8)
        )
        story.append(Image(str(src_chart), width=520, height=195))
        story.append(Spacer(1, 10))

    story.append(Paragraph("SECTION 03", st_sec_eye))
    story.append(
        Paragraph("Top Systemic Emergence Patterns (Ranked by Epsilon)", st_sec)
    )
    story.append(HRFlowable(width="100%", thickness=0.8, color=SLATE_200, spaceAfter=8))

    if top_groups_df.empty:
        story.append(
            Paragraph(
                "No pattern groups synthesized yet. Run `oasios tracker sweep` to collect signals.",
                st_body,
            )
        )
    else:
        rows = [
            [
                Paragraph("Group ID", st_th),
                Paragraph("Primary Type", st_th),
                Paragraph("Description", st_th),
                Paragraph("Epsilon", st_th),
                Paragraph("Kappa", st_th),
                Paragraph("Xi", st_th),
            ]
        ]
        for _, r in top_groups_df.iterrows():
            rows.append(
                [
                    Paragraph(escape(str(r["group_id"])[:12]), st_tc),
                    Paragraph(escape(str(r["primary_type"])), st_tc),
                    Paragraph(escape(str(r["description"])[:120]), st_tc),
                    Paragraph(f"{safe_float(r['epsilon']):.3f}", st_tc),
                    Paragraph(f"{safe_float(r['kappa']):.2f}", st_tc),
                    Paragraph(f"{safe_float(r['xi']):.2f}", st_tc),
                ]
            )
        gtbl = Table(rows, colWidths=[72, 105, 228, 45, 45, 45], repeatRows=1)
        gtbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), SLATE_100),
                    ("LINEABOVE", (0, 0), (-1, 0), 0.8, SLATE_300),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.8, SLATE_300),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.4, SLATE_200),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_50]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(gtbl)

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: NumberedCanvas(
            *args, report_date=now_dt.strftime("%Y-%m-%d"), **kwargs
        ),
    )
    print(f"Report generated: {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    create_pdf_report()
