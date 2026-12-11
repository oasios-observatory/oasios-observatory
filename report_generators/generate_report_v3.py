# report_generators/generate_report_v3.py
"""
OASIOS Observatory Trajectory & Signal Intelligence Report Generator (v4).
Produces a structured multi-section analytical research dossier PDF (`ASI_Report.pdf`)
matching the OASIOS Observatory visual specification.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
import re
from html import escape
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from oasios.analyzer.telemetry import collect_observatory_telemetry

CURRENT_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = CURRENT_DIR / "charts"

# ── Color Palette (Warm Amber / Yellow) ────────────────────────────────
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
CALLOUT_BG = colors.HexColor("#FEF3C7")

CHART_PURPLE = "#D97706"
CHART_CYAN = "#F59E0B"
CHART_EMERALD = "#15803D"


class NumberedCanvas(canvas.Canvas):
    """Canvas that adds running header (pages 2+) and 'Page X of Y' footer."""

    def __init__(self, *args: Any, report_date: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: List[Dict[str, Any]] = []
        self._report_date = report_date

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        width, height = letter
        self.saveState()

        # Running header on pages 2..N
        if page_num > 1:
            self.setFont("Helvetica", 8)
            self.setFillColor(SLATE_500)
            self.drawString(
                36,
                height - 26,
                "OASIOS Observatory | OASIOS Observatory Trajectory & Signal Intelligence Report",
            )
            self.setStrokeColor(SLATE_200)
            self.setLineWidth(0.5)
            self.line(36, height - 32, width - 36, height - 32)

        # Running footer on every page
        self.setStrokeColor(SLATE_200)
        self.setLineWidth(0.5)
        self.line(36, 36, width - 36, 36)
        self.setFont("Helvetica", 8)
        self.setFillColor(SLATE_500)
        self.drawString(36, 24, f"OASIOS Analytical Report  |  {self._report_date}")
        self.drawRightString(width - 36, 24, f"Page {page_num} of {total_pages}")
        self.restoreState()


def _build_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "BannerEyebrow": ParagraphStyle(
            "BannerEyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=11,
            textColor=INDIGO_LIGHT,
        ),
        "BannerTitle": ParagraphStyle(
            "BannerTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=colors.white,
            spaceBefore=4,
            spaceAfter=6,
        ),
        "BannerSub": ParagraphStyle(
            "BannerSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#FEF3C7"),
        ),
        "SectionEyebrow": ParagraphStyle(
            "SectionEyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=INDIGO,
            spaceBefore=8,
        ),
        "SectionHeading": ParagraphStyle(
            "SectionHeading",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=SLATE_900,
            spaceAfter=4,
        ),
        "FigureTitle": ParagraphStyle(
            "FigureTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=SLATE_900,
            spaceBefore=6,
            spaceAfter=6,
        ),
        "KpiLabel": ParagraphStyle(
            "KpiLabel",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=SLATE_500,
        ),
        "KpiValue": ParagraphStyle(
            "KpiValue",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=SLATE_900,
            spaceBefore=3,
            spaceAfter=2,
        ),
        "KpiSub": ParagraphStyle(
            "KpiSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=SLATE_500,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=SLATE_900,
            spaceAfter=3,
        ),
        "CalloutBody": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12.5,
            textColor=SLATE_700,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=SLATE_700,
            spaceAfter=5,
        ),
        "SubHead": ParagraphStyle(
            "SubHead",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=SLATE_900,
            spaceBefore=5,
            spaceAfter=2,
        ),
        "Mono": ParagraphStyle(
            "Mono",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.5,
            leading=10.5,
            textColor=SLATE_700,
        ),
        "TableHead": ParagraphStyle(
            "TableHead",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=SLATE_700,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=SLATE_900,
        ),
        "TableCellMono": ParagraphStyle(
            "TableCellMono",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.2,
            leading=9.5,
            textColor=SLATE_700,
        ),
    }


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\[[0-9]+D\[[A-Za-z]")


def _clean_narrative(raw: str) -> str:
    cleaned = _ANSI_RE.sub("", raw or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    escaped = escape(cleaned)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)


def _section_header(num: str, title: str, st: Dict[str, ParagraphStyle]) -> List[Any]:
    return [
        Paragraph(f"SECTION {num}", st["SectionEyebrow"]),
        Paragraph(escape(title), st["SectionHeading"]),
        HRFlowable(
            width="100%", thickness=0.8, color=SLATE_200, spaceBefore=0, spaceAfter=8
        ),
    ]


def _callout_box(
    title: str, body: str, st: Dict[str, ParagraphStyle], width: float = 540
) -> Table:
    inner = [
        [Paragraph(escape(title), st["CalloutTitle"])],
        [Paragraph(escape(body), st["CalloutBody"])],
    ]
    tbl = Table(inner, colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), CALLOUT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, SLATE_300),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
            ]
        )
    )
    return tbl


def _kpi_grid(kpis: Dict[str, Any], st: Dict[str, ParagraphStyle]) -> Table:
    cards = [
        (
            "METHODS / RUNS",
            f"{kpis['methods_count']}  /  {kpis['total_scenarios']}",
            "Tracked generation regimes",
        ),
        (
            "VALIDATED SCENARIOS",
            f"{kpis['validated_scenarios']}  /  {kpis['total_scenarios']}",
            f"{kpis['pass_rate_pct']}% 3-stage pass rate",
        ),
        (
            "WEAK SIGNALS",
            f"{kpis['weak_signals']}",
            f"{kpis['provenance_links']} provenance records",
        ),
        (
            "DISTINCT REGIMES",
            f"{kpis['distinct_regimes']}",
            f"{kpis['anomalies']} anomalies / {kpis['anomaly_groups']} groups",
        ),
    ]
    row = []
    for label, val, sub in cards:
        cell = [
            Paragraph(label, st["KpiLabel"]),
            Paragraph(val, st["KpiValue"]),
            Paragraph(sub, st["KpiSub"]),
        ]
        row.append(cell)

    tbl = Table([row], colWidths=[132, 132, 132, 132], hAlign="CENTER")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SLATE_50),
                ("BOX", (0, 0), (0, 0), 0.7, SLATE_300),
                ("BOX", (1, 0), (1, 0), 0.7, SLATE_300),
                ("BOX", (2, 0), (2, 0), 0.7, SLATE_300),
                ("BOX", (3, 0), (3, 0), 0.7, SLATE_300),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return tbl


# ── Matplotlib Chart Builders ──────────────────────────────────────────


def _chart_signal_domains(domain_summary: List[Dict[str, Any]], out_path: Path) -> bool:
    if not domain_summary:
        return False
    items = domain_summary[:7][::-1]
    labels = [f"{d['domain']}\nn={d['count']} ({d['share_pct']}%)" for d in items]
    rel = [d["mean_relevance"] for d in items]
    conf = [d["mean_confidence"] for d in items]

    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
    y = np.arange(len(items))
    h = 0.34
    ax.barh(
        y + h / 2,
        rel,
        height=h,
        color=CHART_PURPLE,
        label="Mean Relevance Score (0.00 - 1.00)",
    )
    ax.barh(
        y - h / 2,
        conf,
        height=h,
        color=CHART_CYAN,
        label="Mean Confidence Score (0.00 - 1.00)",
    )

    for idx, (r_val, c_val) in enumerate(zip(rel, conf)):
        ax.text(
            1.03,
            idx,
            f"{r_val:.2f} / {c_val:.2f}",
            va="center",
            fontsize=8,
            color="#334155",
            family="monospace",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, color="#0F172A")
    ax.set_xlim(0, 1.24)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(
        ["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="#64748B"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, 1.15),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _chart_trajectory_comparison(
    dim_stats: List[Dict[str, Any]], spec_n: int, evid_n: int, out_path: Path
) -> bool:
    if not dim_stats:
        return False
    items = dim_stats[::-1]
    labels = [d["label"] for d in items]
    spec_vals = [d["spec_mean"] for d in items]
    evid_vals = [d["evid_mean"] for d in items]

    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
    y = np.arange(len(items))
    h = 0.34
    ax.barh(
        y + h / 2,
        spec_vals,
        height=h,
        color=CHART_PURPLE,
        label=f"Speculative (n={spec_n})",
    )
    ax.barh(
        y - h / 2,
        evid_vals,
        height=h,
        color=CHART_EMERALD,
        label=f"Evidence/GA/Multi (n={evid_n})",
    )

    for idx, (sv, ev) in enumerate(zip(spec_vals, evid_vals)):
        ax.text(
            1.03,
            idx,
            f"{sv:.2f} | {ev:.2f}",
            va="center",
            fontsize=8,
            color="#334155",
            family="monospace",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color="#0F172A")
    ax.set_xlim(0, 1.24)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(
        ["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="#64748B"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, 1.15),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _chart_regime_distribution(
    regime_summary: List[Dict[str, Any]], total_scenarios: int, out_path: Path
) -> bool:
    if not regime_summary:
        return False
    items = regime_summary[:8][::-1]
    labels = [r["tag"] for r in items]
    spec_v = np.array([r["speculative"] for r in items])
    evid_v = np.array([r["evidence_ga"] for r in items])
    max_x = max(1, int(max(spec_v + evid_v)))

    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=200)
    y = np.arange(len(items))
    ax.barh(y, spec_v, height=0.52, color=CHART_PURPLE, label="Speculative Scenarios")
    ax.barh(
        y,
        evid_v,
        left=spec_v,
        height=0.52,
        color=CHART_EMERALD,
        label="Evidence/GA/Multi Scenarios",
    )

    denom = max(1, total_scenarios)
    for idx, tot in enumerate(spec_v + evid_v):
        pct = 100.0 * tot / denom
        ax.text(
            max_x * 1.04,
            idx,
            f"{int(tot)} ({pct:.1f}%)",
            va="center",
            fontsize=8,
            color="#334155",
            family="monospace",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, color="#0F172A", family="monospace")
    ax.set_xlim(0, max_x * 1.25)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, 1.16),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _chart_validation_or_calibration(telemetry: Dict[str, Any], out_path: Path) -> bool:
    cals = telemetry.get("calibrations", [])
    fig, ax = plt.subplots(figsize=(7.6, 2.7), dpi=200)
    if cals:
        items = cals[:8][::-1]
        labels = [f"{c['file'][:22]} ({c['model']})" for c in items]
        rates = [float(c["first_pass"]) for c in items]
        ax.barh(
            np.arange(len(items)),
            rates,
            height=0.5,
            color=CHART_EMERALD,
            label="First-Pass Valid Rate (%)",
        )
        for idx, c in enumerate(items):
            ax.text(
                102,
                idx,
                f"{c['first_pass']:.0f}% | {c['latency']:.1f}s",
                va="center",
                fontsize=8,
                color="#334155",
                family="monospace",
            )
        ax.set_yticks(np.arange(len(items)))
        ax.set_yticklabels(labels, fontsize=7.5, color="#0F172A", family="monospace")
        ax.set_xlim(0, 125)
    else:
        stages = telemetry.get("stage_summary", [])
        labels = [f"{s['stage'].capitalize()} Audit" for s in stages]
        rates = [s["pass_rate"] for s in stages]
        ax.barh(
            np.arange(len(stages)),
            rates,
            height=0.45,
            color=CHART_EMERALD,
            label="Live 3-Stage Validation Pass Rate (%)",
        )
        for idx, s in enumerate(stages):
            ax.text(
                102,
                idx,
                f"{s['passed']}/{s['checks']} ({s['pass_rate']}%)",
                va="center",
                fontsize=8,
                color="#334155",
                family="monospace",
            )
        ax.set_yticks(np.arange(len(stages)))
        ax.set_yticklabels(labels, fontsize=8.5, color="#0F172A")
        ax.set_xlim(0, 128)

    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _wrap_chart_card(img_path: Path, width: float = 536, height: float = 240) -> Table:
    img = Image(str(img_path), width=width - 16, height=height)
    tbl = Table([[img]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.7, SLATE_300),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _styled_table(rows: List[List[Any]], col_widths: List[float]) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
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
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


# ── PDF Document Builder ───────────────────────────────────────────────


def build_pdf(output_path: str | Path, telemetry: Dict[str, Any] | None = None) -> Path:
    data = telemetry or collect_observatory_telemetry()
    out = Path(output_path)
    os.makedirs(CHARTS_DIR, exist_ok=True)
    st = _build_styles()

    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        topMargin=42,
        bottomMargin=46,
        leftMargin=36,
        rightMargin=36,
    )
    story: List[Any] = []
    kpis = data["kpis"]

    # ── Page 1 Dark Navy Header Banner ─────────────────────────────────
    banner_rows = [
        [
            Paragraph(
                "OASIOS OBSERVATORY  |  ANALYTICAL RESEARCH DOSSIER",
                st["BannerEyebrow"],
            )
        ],
        [
            Paragraph(
                "OASIOS Observatory Trajectory & Signal Intelligence Report",
                st["BannerTitle"],
            )
        ],
        [
            Paragraph(
                f"Comparative ASI Parameterization, Validation Audit, and Scenario Dossier  |  "
                f"Prepared by: OASIOS Research Observatory  |  Generated: {data['generated_at']}",
                st["BannerSub"],
            )
        ],
    ]
    banner = Table(banner_rows, colWidths=[540])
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

    # ── SECTION 01: Executive Overview ───────────────────────────────────
    story.extend(
        _section_header("01", "Executive Overview & Observatory Telemetry", st)
    )
    story.append(_kpi_grid(kpis, st))
    story.append(Spacer(1, 10))

    lead_dom = data["domain_summary"][0] if data["domain_summary"] else None
    lead_text = (
        f"The empirical signal corpus concentrates in {lead_dom['domain']} "
        f"({lead_dom['count']} signals, {lead_dom['share_pct']}% share, mean relevance {lead_dom['mean_relevance']:.3f})."
        if lead_dom
        else "No weak signals are currently ingested in asi_precursors.db."
    )
    synth_body = (
        f"This analytical dossier synthesizes {kpis['total_scenarios']} ASI scenarios across "
        f"{kpis['methods_count']} generation method(s) ({kpis['validated_scenarios']} validated, "
        f"{kpis['pass_rate_pct']}% pass rate) alongside {kpis['weak_signals']} weak signals and "
        f"{kpis['provenance_links']} provenance records. {lead_text}"
    )
    story.append(_callout_box("Executive Synthesis", synth_body, st))
    story.append(Spacer(1, 10))

    # ── SECTION 02: Signal Intelligence & Thematic Trends ──────────────
    story.extend(
        _section_header("02", "Signal Intelligence & Thematic Trend Analysis", st)
    )
    fig1_path = CHARTS_DIR / "fig1_signal_domains.png"
    if _chart_signal_domains(data["domain_summary"], fig1_path):
        story.append(
            KeepTogether(
                [
                    Paragraph(
                        "Figure 1: Signal Corpus Distribution & Mean Relevance by Domain",
                        st["FigureTitle"],
                    ),
                    _wrap_chart_card(fig1_path, height=235),
                ]
            )
        )
        story.append(Spacer(1, 8))
        full_rel = sum(s["relevance"] for s in data["signals"]) / max(
            1, len(data["signals"])
        )
        full_conf = sum(s["confidence"] for s in data["signals"]) / max(
            1, len(data["signals"])
        )
        story.append(
            _callout_box(
                "Interpretation of Figure 1",
                f"Figure 1 contrasts signal volume against mean domain relevance and confidence across "
                f"{len(data['domain_summary'])} active classifications. Across the full corpus of "
                f"{len(data['signals'])} signals, mean relevance is {full_rel:.3f} and mean confidence is {full_conf:.3f}.",
                st,
            )
        )
        story.append(Spacer(1, 10))
    else:
        story.append(
            Paragraph(
                "No precursor signals available yet. Run `oasios tracker sweep` to populate Figure 1.",
                st["Body"],
            )
        )

    # Table 1: Signal Corpus
    if data["signals"]:
        story.append(
            Paragraph(
                "Table 1: Ingested Weak Signal Corpus & Provenance Ledger (Top 30 by Relevance)",
                st["FigureTitle"],
            )
        )
        t1_rows = [
            [
                Paragraph("Signal Title", st["TableHead"]),
                Paragraph("Classification", st["TableHead"]),
                Paragraph("Source", st["TableHead"]),
                Paragraph("Rel.", st["TableHead"]),
                Paragraph("Conf.", st["TableHead"]),
                Paragraph("Date", st["TableHead"]),
            ]
        ]
        for sig in data["signals"][:30]:
            t1_rows.append(
                [
                    Paragraph(escape(sig["title"][:95]), st["TableCell"]),
                    Paragraph(escape(sig["classification"]), st["TableCellMono"]),
                    Paragraph(escape(sig["source"]), st["TableCellMono"]),
                    Paragraph(f"{sig['relevance']:.3f}", st["TableCellMono"]),
                    Paragraph(f"{sig['confidence']:.2f}", st["TableCellMono"]),
                    Paragraph(escape(sig["collected_at"]), st["TableCellMono"]),
                ]
            )
        story.append(_styled_table(t1_rows, [200, 120, 72, 42, 42, 64]))
        story.append(Spacer(1, 10))

    # Table 1B: Thematic Trends
    if data["thematic_trends"]:
        story.append(
            Paragraph(
                "Table 1B: Multi-Signal Thematic Trend Extraction", st["FigureTitle"]
            )
        )
        t1b_rows = [
            [
                Paragraph("Thematic Term", st["TableHead"]),
                Paragraph("Signals", st["TableHead"]),
                Paragraph("Share", st["TableHead"]),
                Paragraph("Mean Rel.", st["TableHead"]),
                Paragraph("Contributing Classifications", st["TableHead"]),
            ]
        ]
        for tr in data["thematic_trends"]:
            t1b_rows.append(
                [
                    Paragraph(escape(tr["theme"]), st["TableCell"]),
                    Paragraph(str(tr["count"]), st["TableCellMono"]),
                    Paragraph(f"{tr['share_pct']}%", st["TableCellMono"]),
                    Paragraph(f"{tr['mean_relevance']:.3f}", st["TableCellMono"]),
                    Paragraph(escape(tr["classifications"]), st["TableCellMono"]),
                ]
            )
        story.append(_styled_table(t1b_rows, [145, 45, 45, 55, 250]))
        story.append(Spacer(1, 8))

    # ── SECTION 03: Comparative Trajectory Analysis ────────────────────
    story.extend(
        _section_header(
            "03", "Comparative Trajectory Analysis (Speculative vs. Evidence/GA)", st
        )
    )
    fig2_path = CHARTS_DIR / "fig2_trajectory_means.png"
    if _chart_trajectory_comparison(
        data["dim_stats"],
        data["speculative_count"],
        data["evidence_ga_count"],
        fig2_path,
    ):
        story.append(
            KeepTogether(
                [
                    Paragraph(
                        "Figure 2: Speculative vs. Evidence/GA Normalized Trajectory Means [0.00 - 1.00]",
                        st["FigureTitle"],
                    ),
                    _wrap_chart_card(fig2_path, height=235),
                ]
            )
        )
        story.append(Spacer(1, 8))
        story.append(
            _callout_box(
                "Interpretation of Figure 2",
                f"Figure 2 compares mean normalized [0.00-1.00] ontology dimensions for Speculative "
                f"(n={data['speculative_count']}) versus Evidence-Based/GA/Multi-ASI (n={data['evidence_ga_count']}) "
                f"trajectories across eight core structural indicators.",
                st,
            )
        )
        story.append(Spacer(1, 10))

    story.append(
        Paragraph("Table 2: Ontology Parameter Statistics by Method", st["FigureTitle"])
    )
    t2_rows = [
        [
            Paragraph("Parameter Metric", st["TableHead"]),
            Paragraph("Unit", st["TableHead"]),
            Paragraph("Spec Mean", st["TableHead"]),
            Paragraph("Spec Range", st["TableHead"]),
            Paragraph("Evid/GA Mean", st["TableHead"]),
            Paragraph("Evid/GA Range", st["TableHead"]),
        ]
    ]
    for d in data["dim_stats"]:
        t2_rows.append(
            [
                Paragraph(escape(d["label"]), st["TableCell"]),
                Paragraph("0-1", st["TableCellMono"]),
                Paragraph(f"{d['spec_mean']:.2f}", st["TableCellMono"]),
                Paragraph(
                    f"{d['spec_min']:.2f} - {d['spec_max']:.2f}", st["TableCellMono"]
                ),
                Paragraph(f"{d['evid_mean']:.2f}", st["TableCellMono"]),
                Paragraph(
                    f"{d['evid_min']:.2f} - {d['evid_max']:.2f}", st["TableCellMono"]
                ),
            ]
        )
    story.append(_styled_table(t2_rows, [150, 42, 70, 98, 80, 100]))
    story.append(Spacer(1, 10))

    # ── SECTION 04: Analytical Regime Distribution & Matrix ────────────
    story.extend(
        _section_header(
            "04", "Analytical Regime Distribution & Scenario Parameter Matrix", st
        )
    )
    fig3_path = CHARTS_DIR / "fig3_regime_distribution.png"
    if _chart_regime_distribution(
        data["regime_summary"], kpis["total_scenarios"], fig3_path
    ):
        story.append(
            KeepTogether(
                [
                    Paragraph(
                        "Figure 3: Analytical Regime Tag Prevalence by Generation Method",
                        st["FigureTitle"],
                    ),
                    _wrap_chart_card(fig3_path, height=210),
                ]
            )
        )
        story.append(Spacer(1, 8))
        top_reg = data["regime_summary"][0]["tag"] if data["regime_summary"] else "n/a"
        story.append(
            _callout_box(
                "Interpretation of Figure 3",
                f"Figure 3 decomposes {len(data['regime_summary'])} deterministic analytical regime tags derived from "
                f"scenario ontology parameters. '{top_reg}' is the most frequent attractor across the corpus.",
                st,
            )
        )
        story.append(Spacer(1, 10))

    if data["scenarios"]:
        story.append(
            Paragraph(
                f"Table 3: Scenario Emergence & Ontology Matrix (n={len(data['scenarios'])})",
                st["FigureTitle"],
            )
        )
        t3_rows = [
            [
                Paragraph("Scenario Title", st["TableHead"]),
                Paragraph("Method", st["TableHead"]),
                Paragraph("Agency", st["TableHead"]),
                Paragraph("Align.", st["TableHead"]),
                Paragraph("Decep.", st["TableHead"]),
                Paragraph("P(E)", st["TableHead"]),
                Paragraph("PI", st["TableHead"]),
                Paragraph("Status", st["TableHead"]),
            ]
        ]
        for sc in data["scenarios"][:25]:
            m = sc["metrics"]
            t3_rows.append(
                [
                    Paragraph(escape(sc["title"][:60]), st["TableCell"]),
                    Paragraph(escape(sc["method"][:18]), st["TableCellMono"]),
                    Paragraph(f"{m['agency_level']:.2f}", st["TableCellMono"]),
                    Paragraph(f"{m['alignment_score']:.2f}", st["TableCellMono"]),
                    Paragraph(f"{m['deceptiveness']:.2f}", st["TableCellMono"]),
                    Paragraph(f"{m['emergence_probability']:.3f}", st["TableCellMono"]),
                    Paragraph(f"{m['plausibility_index']:.2f}", st["TableCellMono"]),
                    Paragraph(
                        "validated" if sc["validated"] else "flagged",
                        st["TableCellMono"],
                    ),
                ]
            )
        story.append(_styled_table(t3_rows, [165, 95, 44, 44, 44, 48, 42, 58]))
        story.append(Spacer(1, 10))

    # ── SECTION 05: 3-Stage Validation Audit ───────────────────────────
    story.extend(
        _section_header("05", "3-Stage Validation Audit & Calibration Benchmarks", st)
    )
    fig4_path = CHARTS_DIR / "fig4_validation_audit.png"
    if _chart_validation_or_calibration(data, fig4_path):
        story.append(
            KeepTogether(
                [
                    Paragraph(
                        "Figure 4: Live 3-Stage Validation & Historical Calibration Pass Rates",
                        st["FigureTitle"],
                    ),
                    _wrap_chart_card(fig4_path, height=180),
                ]
            )
        )
        story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "Table 4A: Live Observatory 3-Stage Validation Summary", st["FigureTitle"]
        )
    )
    t4a_rows = [
        [
            Paragraph("Validation Stage", st["TableHead"]),
            Paragraph("Checks", st["TableHead"]),
            Paragraph("Passed", st["TableHead"]),
            Paragraph("Pass Rate", st["TableHead"]),
            Paragraph("Errors", st["TableHead"]),
        ]
    ]
    for stg in data["stage_summary"]:
        t4a_rows.append(
            [
                Paragraph(escape(stg["stage"]), st["TableCellMono"]),
                Paragraph(str(stg["checks"]), st["TableCellMono"]),
                Paragraph(str(stg["passed"]), st["TableCellMono"]),
                Paragraph(f"{stg['pass_rate']}%", st["TableCellMono"]),
                Paragraph(str(stg["errors"]), st["TableCellMono"]),
            ]
        )
    story.append(_styled_table(t4a_rows, [160, 95, 95, 95, 95]))
    story.append(Spacer(1, 8))

    if data["calibrations"]:
        story.append(
            Paragraph(
                "Table 4B: Historical Calibration Runs (reports/*.json)",
                st["FigureTitle"],
            )
        )
        t4b_rows = [
            [
                Paragraph("Calibration File", st["TableHead"]),
                Paragraph("Model", st["TableHead"]),
                Paragraph("Total", st["TableHead"]),
                Paragraph("First-Pass", st["TableHead"]),
                Paragraph("Latency", st["TableHead"]),
                Paragraph("LLM Repairs", st["TableHead"]),
            ]
        ]
        for cal in data["calibrations"]:
            t4b_rows.append(
                [
                    Paragraph(escape(cal["file"]), st["TableCellMono"]),
                    Paragraph(escape(str(cal["model"])), st["TableCellMono"]),
                    Paragraph(str(cal["total"]), st["TableCellMono"]),
                    Paragraph(f"{cal['first_pass']}%", st["TableCellMono"]),
                    Paragraph(f"{cal['latency']}s", st["TableCellMono"]),
                    Paragraph(str(cal["llm_calls"]), st["TableCellMono"]),
                ]
            )
        story.append(_styled_table(t4b_rows, [215, 95, 48, 62, 58, 62]))
        story.append(Spacer(1, 8))

    # ── SECTION 06: Featured Scenario Analytical Dossiers ──────────────
    from reportlab.platypus import PageBreak

    story.append(PageBreak())
    story.extend(
        _section_header(
            "06", "Recent Scenarios Analytical Dossier (Featured Trajectories)", st
        )
    )
    featured = data["scenarios"][:4]
    if not featured:
        story.append(
            Paragraph("No scenarios found in data/asi_scenarios.db.", st["Body"])
        )
    for idx, sc in enumerate(featured, start=1):
        sjson = sc["scenario_json"]
        content = sjson.get("scenario_content", {})
        m = sc["metrics"]
        tags_str = ", ".join(sc["regime_tags"])
        status_str = "validated" if sc["validated"] else "flagged"

        header_card = Table(
            [
                [
                    Paragraph(
                        f"Scenario {idx}: {escape(sc['title'])}", st["SectionHeading"]
                    )
                ],
                [
                    Paragraph(
                        f"method={escape(sc['method'])} | created={escape(sc['created_at'])} | "
                        f"P(E)={m['emergence_probability']:.4f} | PI={m['plausibility_index']:.3f} | status={status_str}",
                        st["Mono"],
                    )
                ],
            ],
            colWidths=[540],
        )
        header_card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), SLATE_100),
                    ("BOX", (0, 0), (-1, -1), 0.7, SLATE_300),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )

        block: List[Any] = [header_card, Spacer(1, 6)]
        narrative = str(content.get("narrative") or "No narrative recorded.")
        block.append(Paragraph(_clean_narrative(narrative), st["Body"]))
        block.append(
            Paragraph(
                f"<font color='#B45309'>Regime Tags: {escape(tags_str)}</font>",
                st["Mono"],
            )
        )
        block.append(Spacer(1, 4))

        timeline = content.get("timeline", {})
        phases = timeline.get("phases", []) if isinstance(timeline, dict) else []
        if phases:
            for ph in phases[:4]:
                if isinstance(ph, dict):
                    pname = ph.get("name") or ph.get("phase") or "Phase"
                    pdesc = ph.get("description") or ph.get("summary") or ""
                    if pdesc:
                        block.append(Paragraph(escape(str(pname)), st["SubHead"]))
                        block.append(Paragraph(escape(str(pdesc)), st["Body"]))

        # Snapshot box
        snap_text = (
            f"<b>Trajectory Parameter Snapshot</b><br/>"
            f"agency={m['agency_level']:.3f} | autonomy={m['autonomy_degree']:.3f} | "
            f"alignment={m['alignment_score']:.3f} | deception={m['deceptiveness']:.3f}<br/>"
            f"opacity={m['opacity']:.3f} | oversight={m['oversight_effectiveness']:.3f} | "
            f"resilience={m['substrate_resilience']:.3f} | plausibility={m['plausibility_index']:.3f}"
        )
        snap_box = Table([[Paragraph(snap_text, st["Mono"])]], colWidths=[540])
        snap_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), SLATE_50),
                    ("BOX", (0, 0), (-1, -1), 0.6, SLATE_300),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        block.append(Spacer(1, 4))
        block.append(snap_box)
        block.append(Spacer(1, 14))
        story.append(KeepTogether(block[:4]))
        story.extend(block[4:])

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: NumberedCanvas(
            *args, report_date=data["generated_date"], **kwargs
        ),
    )
    return out


def main() -> Path:
    print("Collecting observatory telemetry...")
    telemetry = collect_observatory_telemetry()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    out_path = CURRENT_DIR / f"ASI_Report_{ts}.pdf"
    build_pdf(out_path, telemetry=telemetry)
    print(
        f"Report generated: {out_path} "
        f"({telemetry['kpis']['total_scenarios']} scenarios, {telemetry['kpis']['weak_signals']} signals)"
    )
    return out_path


if __name__ == "__main__":
    main()
