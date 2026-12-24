# -*- coding: utf-8 -*-
"""
Generate all publication-grade vector figures (SVG + PDF + PNG previews)
for the IST manuscript:
  "Method-First or Whole-Class Repair? An Empirical Study of
   LLM-Generated Classes"

Outputs:
  - PDFs -> c:/Users/Administrator/Desktop/vsys/paper_ist/figs/*.pdf
  - SVGs -> c:/Users/Administrator/Desktop/论文latex/ist_figs_svg/*.svg (and paper_ist/svg/)
  - PNG previews -> scratch/ist_fig_previews/*.png
"""
import csv
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(r"c:\Users\Administrator\Desktop\vsys")
OUT_PDF = ROOT / "paper_ist" / "figs"
OUT_SVG_LOCAL = ROOT / "paper_ist" / "svg"
OUT_SVG_DESKTOP = Path(r"c:\Users\Administrator\Desktop\论文latex\ist_figs_svg")
OUT_PNG = Path(r"C:\Users\Administrator\.gemini\antigravity\brain\93913966-fa68-4bc1-84f5-803dbbf72405\scratch\ist_fig_previews")

for d in (OUT_PDF, OUT_SVG_LOCAL, OUT_SVG_DESKTOP, OUT_PNG):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

C_GRAY = "#6C7A89"
C_BLUE = "#1B5E8A"
C_TEAL = "#138A72"
C_AMBER = "#D9822B"
C_RED = "#C0392B"
C_PURPLE = "#6C5CE7"
C_DARK = "#1E2D3D"


def save_all(fig, name: str):
    fig.savefig(OUT_PDF / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_SVG_LOCAL / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT_SVG_DESKTOP / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT_PNG / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {name} (.pdf + .svg + .png)")


# =============================================================================
# Fig 1: Reference-Style Publication-Grade SCI Architecture & Workflow Diagram
# =============================================================================
def make_fig1_arch():
    from matplotlib.path import Path as MPath
    fig, ax = plt.subplots(figsize=(14.6, 8.35))
    ax.set_xlim(0, 146)
    ax.set_ylim(0, 84)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Refined academic color palette matching clean modern SCI diagram style
    SLATE = "#1E293B"
    MUTED = "#475569"
    BLUE = "#2563EB"
    BLUE_DARK = "#1D4ED8"
    BLUE_BG = "#EFF6FF"
    BLUE_BD = "#93C5FD"
    AMBER = "#D97706"
    AMBER_BG = "#FFFBEB"
    AMBER_BD = "#FCD34D"
    PURPLE = "#7C3AED"
    PURPLE_BG = "#F5F3FF"
    PURPLE_BD = "#C4B5FD"
    GREEN = "#16A34A"
    GREEN_DARK = "#15803D"
    GREEN_BG = "#F0FDF4"
    GREEN_BD = "#86EFAC"
    RED = "#DC2626"
    RED_BG = "#FEF2F2"
    RED_BD = "#FCA5A5"
    GRAY_BG = "#F1F5F9"
    GRAY_BD = "#CBD5E1"
    GOLD_BG = "#FACC15"

    def rbox(x, y, w, h, fc="white", ec=GRAY_BD, lw=1.2, r=1.0, ls="-", z=2):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
        )
        ax.add_patch(p)
        return p

    def pill_section(x, y, w, h, title, ec, bg="white", title_w=34, z=1):
        rbox(x, y, w, h, fc=bg, ec=ec, lw=1.55, r=1.8, z=z)
        px = x + (w - title_w) / 2
        py = y + h - 1.75
        rbox(px, py, title_w, 3.5, fc="white", ec=ec, lw=1.45, r=1.1, z=z + 3)
        ax.text(x + w / 2, py + 1.75, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=SLATE, zorder=z + 4)

    def label_pill(cx, cy, text, ec, fc="white", tc=None, fs=6.8, pad=0.28, z=10):
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=tc or ec,
                bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.45",
                          fc=fc, ec=ec, lw=1.0),
                zorder=z)

    def diamond(cx, cy, rx, ry, label, fc="white", ec=SLATE, tc=SLATE, fs=6.8, z=6):
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        ax.add_patch(patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec,
                                     linewidth=1.25, zorder=z))
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=tc, linespacing=1.15, zorder=z + 1)

    def ortho_arrow(pts, col=BLUE, ls="-", lw=1.45, z=8):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=col, linestyle=ls, linewidth=lw,
                    solid_capstyle="round", solid_joinstyle="round", zorder=z)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.48",
                            color=col, lw=lw, linestyle=ls),
            zorder=z
        )

    # =========================================================================
    # TOP HEADER BAR & LEGEND
    # =========================================================================
    ax.text(12.2, 81.3, "Direct LLM (Group A)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=SLATE)
    # Divider between Direct baseline and Proposed pipeline
    ax.plot([24.4, 24.4], [1.2, 82.8], color="#94A3B8", lw=1.2, zorder=1)

    # Logo icon + Title on right
    rbox(26.4, 79.6, 3.3, 3.3, fc="white", ec=SLATE, lw=1.35, r=0.8, z=4)
    ax.plot([27.25, 28.05, 28.85], [82.0, 80.35, 82.0], color=BLUE, lw=1.5, zorder=5)
    for cx, cy, c in [(27.25, 82.0, BLUE), (28.85, 82.0, GREEN), (28.05, 80.35, AMBER)]:
        ax.add_patch(patches.Circle((cx, cy), 0.33, fc=c, ec="white", lw=0.5, zorder=6))
    ax.text(30.7, 81.25, "Selective Repair Pipeline", ha="left", va="center",
            fontsize=10.6, fontweight="bold", color=SLATE)

    # Top-right Legend (well-spaced, zero overlap)
    legend_items = [
        (64.5, BLUE, "-", "Forward Flow"),
        (80.5, AMBER, "-", "Scope Routing"),
        (97.0, PURPLE, "-", "Fallback / Repr."),
        (114.5, RED, "--", "Failure Feedback"),
        (132.5, GREEN, "-", "Pass / Freeze"),
    ]
    for lx, lcol, lls, ltxt in legend_items:
        if lls == "--":
            ax.plot([lx, lx + 2.0], [81.25, 81.25], color=lcol, ls="--", lw=1.8, zorder=5)
        else:
            rbox(lx, 80.7, 1.3, 1.1, fc=lcol, ec=lcol, lw=0.6, r=0.3, z=5)
        ax.text(lx + (2.4 if lls == "--" else 1.8), 81.25, ltxt, ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=MUTED)

    # =========================================================================
    # LEFT COLUMN: Direct LLM Baseline with Concrete ClassEval Example
    # =========================================================================
    # Task Spec x card
    rbox(1.6, 56.4, 21.0, 21.8, fc=GRAY_BG, ec=GRAY_BD, lw=1.1, r=1.4, z=1)
    ax.text(12.1, 76.2, "Task Spec x", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=SLATE, zorder=3)
    # Mini code card inside Task Spec (illustrative excerpt adapted from ClassEval_21)
    rbox(2.6, 57.6, 19.0, 16.8, fc="white", ec="#94A3B8", lw=0.95, r=0.9, z=2)
    spec_lines = [
        ("class Classroom:", BLUE_DARK, True),
        (" def add_course(self, c):", SLATE, True),
        ("  if self.check_course_conflict(c):", MUTED, False),
        ("   self.courses.append(c)", MUTED, False),
        (" def check_course_conflict(self,c):", SLATE, True),
        ("  # overlap: s1<=e2, s2<=e1", MUTED, False),
        (" def remove_course(self, c):", SLATE, True),
    ]
    for i, (ln, col, bld) in enumerate(spec_lines):
        ax.text(3.0, 72.7 - i * 2.15, ln, ha="left", va="center",
                family="monospace", fontsize=4.4, fontweight="bold" if bld else "normal",
                color=col, zorder=4)

    # Public Test Suite T_pub pill
    rbox(1.6, 48.4, 21.0, 5.4, fc=GRAY_BG, ec="#94A3B8", lw=1.1, r=1.1, z=2)
    ax.text(12.1, 51.9, "Public Tests T_pub", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=SLATE, zorder=4)
    ax.text(12.1, 49.7, "Isolated from unseen T_priv", ha="center", va="center",
            fontsize=6.4, color=MUTED, zorder=4)

    # LLM pill
    rbox(6.4, 41.4, 11.4, 3.6, fc="white", ec="#64748B", lw=1.25, r=0.8, z=2)
    ax.text(12.1, 43.2, "LLM (R1)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=SLATE, zorder=4)

    # Frozen Draft C_0 (Failed Example) card
    rbox(1.6, 6.2, 21.0, 31.8, fc=GRAY_BG, ec=GRAY_BD, lw=1.1, r=1.4, z=1)
    ax.text(12.1, 36.1, "Frozen Draft C_0", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=SLATE, zorder=3)
    rbox(2.6, 7.4, 19.0, 26.8, fc="white", ec="#94A3B8", lw=0.95, r=0.9, z=2)
    # Red X badge on top right of code box
    ax.add_patch(patches.Circle((20.8, 33.4), 1.3, fc="white", ec=RED, lw=1.5, zorder=6))
    ax.text(20.8, 33.4, "X", ha="center", va="center", fontsize=7.8, fontweight="bold", color=RED, zorder=7)

    draft_lines = [
        ("class Classroom:", BLUE_DARK, True),
        (" def add_course(self, c):", SLATE, True),
        ("  if self.check_course_conflict(c):", MUTED, False),
        ("   self.courses.append(c)", MUTED, False),
        (" def check_course_conflict(self,c):", SLATE, True),
        ("  # strict < misses boundary =", RED, False),
        ("  if s1<e2 and s2<e1: return False", RED, True),
    ]
    for i, (ln, col, bld) in enumerate(draft_lines):
        ax.text(3.0, 32.1 - i * 2.02, ln, ha="left", va="center",
                family="monospace", fontsize=4.4, fontweight="bold" if bld else "normal",
                color=col, zorder=4)

    # Yellow highlight callouts
    rbox(3.4, 13.4, 17.4, 4.4, fc=GOLD_BG, ec=AMBER, lw=0.9, r=0.7, z=4)
    ax.text(12.1, 15.6, "Localized 1-method bug\n(other methods pass)",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=SLATE, zorder=5)

    rbox(3.4, 8.3, 17.4, 4.1, fc="#FEF3C7", ec=AMBER, lw=0.9, r=0.7, z=4)
    ax.text(12.1, 10.35, "Whole-class rewrite wastes\ntokens & risks regressions",
            ha="center", va="center", fontsize=5.85, fontweight="bold", color="#92400E", zorder=5)

    # Direct column arrows
    ortho_arrow([(1.6, 66.0), (0.6, 66.0), (0.6, 43.2), (6.2, 43.2)], col=MUTED, lw=1.2)
    ortho_arrow([(12.1, 41.4), (12.1, 38.2)], col=MUTED, lw=1.35)

    # =========================================================================
    # MODULE 1 (Top-Left): 1. Shared Draft Generation & Public Verification
    # =========================================================================
    pill_section(27.0, 45.2, 53.5, 31.2, "1. Shared Draft Generation & Public Verification",
                 ec=AMBER, bg="white", title_w=46.5, z=1)

    # 1.1 Spec Normalization & Compact R1
    rbox(28.6, 47.0, 24.4, 26.0, fc=AMBER_BG, ec=AMBER_BD, lw=1.1, r=1.2, z=2)
    ax.text(40.8, 70.9, "1.1 Spec Norm. & Compact R1", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=SLATE, zorder=4)
    rbox(29.8, 48.4, 22.0, 20.6, fc="white", ec="#FDE68A", lw=0.95, r=0.9, z=3)
    ax.text(30.8, 67.2, "Stage", ha="left", va="center",
            fontsize=6.5, fontweight="bold", color=SLATE, zorder=5)
    ax.text(50.8, 67.2, "Scope / Cap", ha="right", va="center",
            fontsize=6.3, fontweight="bold", color=AMBER, zorder=5)
    # Mini bar visual (no unsourced percentages)
    bars = [
        ("Raw Spec", 9.6, "#93C5FD", "full"),
        ("Norm. Spec", 7.2, "#60A5FA", "clean"),
        ("Compact R1", 5.6, AMBER, "B_r1"),
        ("0-Tok Imp.", 2.2, GREEN, "0 tok"),
    ]
    for idx, (blbl, bw, bcol, btag) in enumerate(bars):
        by = 64.0 - idx * 2.7
        ax.text(30.6, by, blbl, ha="left", va="center", fontsize=5.9, color=MUTED, zorder=5)
        rbox(37.7, by - 0.62, bw, 1.24, fc=bcol, ec="none", lw=0, r=0.45, z=5)
        ax.text(38.1 + bw, by, btag, ha="left", va="center", fontsize=5.7, fontweight="bold", color=SLATE, zorder=5)

    rbox(30.6, 52.3, 20.4, 2.5, fc=GRAY_BG, ec=GRAY_BD, lw=0.8, r=0.6, z=4)
    ax.text(40.8, 53.55, "Lossless Signatures & Semantics", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=SLATE, zorder=5)
    rbox(30.6, 49.2, 20.4, 2.4, fc=AMBER_BG, ec=AMBER, lw=0.95, r=0.6, z=4)
    ax.text(40.8, 50.4, "Concise Draft C_0 (No Comments)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#92400E", zorder=5)

    # 1.2 Public Test Execution & SHA-256 Freeze
    rbox(55.4, 47.0, 23.6, 26.0, fc=AMBER_BG, ec=AMBER_BD, lw=1.1, r=1.2, z=2)
    ax.text(67.2, 70.9, "1.2 Public Exec & Freeze", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=SLATE, zorder=4)
    rbox(56.6, 48.4, 21.2, 20.6, fc="white", ec="#FDE68A", lw=0.95, r=0.9, z=3)
    trows = [
        ("test_add_course", "PASS", GREEN),
        ("test_remove_course", "PASS", GREEN),
        ("test_conflict_edge", "FAIL", RED),
    ]
    for idx, (tn, st, sc) in enumerate(trows):
        ty = 66.6 - idx * 2.5
        ax.text(57.4, ty, tn, ha="left", va="center", family="monospace", fontsize=5.65, color=SLATE, zorder=5)
        ax.text(77.0, ty, st, ha="right", va="center", family="monospace", fontsize=5.9,
                fontweight="bold", color=sc, zorder=5)
    rbox(57.4, 56.0, 19.6, 3.6, fc=AMBER_BG, ec=AMBER, lw=0.95, r=0.7, z=4)
    ax.text(67.2, 57.8, "Freeze C_0 & draft_sha256\nSame start: Arms A/B/D/E/F",
            ha="center", va="center", fontsize=5.85, fontweight="bold", color="#92400E", zorder=5)
    rbox(57.4, 49.4, 9.3, 5.3, fc=GREEN_BG, ec=GREEN, lw=1.0, r=0.7, z=4)
    ax.text(62.05, 52.05, "Public Pass /\nTimeout\n(Keep C_0)", ha="center", va="center",
            fontsize=5.7, fontweight="bold", color=GREEN_DARK, zorder=5)
    rbox(67.7, 49.4, 9.3, 5.3, fc=RED_BG, ec=RED, lw=1.0, r=0.7, z=4)
    ax.text(72.35, 52.05, "Public Fail\nTrigger\nDiagnostics", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=RED, zorder=5)

    ortho_arrow([(53.0, 60.0), (55.2, 60.0)], col=AMBER, lw=1.45)

    # =========================================================================
    # MODULE 2 (Top-Right): 2. Diagnostics & AST Dependency Scope Gate
    # =========================================================================
    pill_section(86.2, 45.2, 56.4, 31.2, "2. Diagnostics & AST Dependency Scope Gate",
                 ec=PURPLE, bg="white", title_w=43.5, z=1)
    ax.text(114.4, 73.3, "Input: Frozen C_0 + Public Failure Trace  ->  Scope & Target",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=PURPLE, zorder=4)

    # 2.1 Traceback Sanitizer
    rbox(87.8, 47.0, 25.0, 24.6, fc=PURPLE_BG, ec=PURPLE_BD, lw=1.1, r=1.2, z=2)
    ax.text(100.3, 69.7, "2.1 Traceback Sanitizer", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=SLATE, zorder=4)
    rbox(89.0, 48.4, 22.6, 19.4, fc="white", ec="#DDD6FE", lw=0.95, r=0.9, z=3)
    rbox(91.2, 63.8, 18.2, 2.8, fc=GRAY_BG, ec="#94A3B8", lw=0.9, r=0.6, z=4)
    ax.text(100.3, 65.2, "Strip unittest Boilerplate", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=SLATE, zorder=5)
    ortho_arrow([(100.3, 63.8), (100.3, 62.0)], col=MUTED, lw=1.1)
    rbox(90.2, 57.8, 20.2, 4.0, fc=RED_BG, ec=RED_BD, lw=0.95, r=0.6, z=4)
    ax.text(100.3, 59.8, "Classify 7 Root Types\nAssertionError: True != False",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=RED, zorder=5)
    ortho_arrow([(100.3, 57.8), (100.3, 55.8)], col=MUTED, lw=1.1)
    rbox(90.2, 49.6, 20.2, 6.0, fc=BLUE_BG, ec=BLUE_BD, lw=0.95, r=0.6, z=4)
    ax.text(100.3, 52.6, "Failing Method Set F\nF = {check_course_conflict}\n|F| = 1  (Localized)",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=BLUE_DARK, zorder=5)

    # 2.2 AST Dependency Graph G=(V, Ec, Es)
    rbox(114.6, 47.0, 26.4, 24.6, fc=PURPLE_BG, ec=PURPLE_BD, lw=1.1, r=1.2, z=2)
    ax.text(127.8, 69.7, "2.2 AST Graph G=(V, E_c, E_s)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=SLATE, zorder=4)
    rbox(115.8, 48.4, 24.0, 19.4, fc="white", ec="#DDD6FE", lw=0.95, r=0.9, z=3)

    # Miniature AST Method Dependency Graph (cleanly spaced below E_s label!)
    ax.text(127.8, 66.2, "E_s: shared self.courses", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=PURPLE, zorder=6)
    rbox(117.0, 61.8, 8.2, 2.9, fc=BLUE_BG, ec=BLUE, lw=1.0, r=0.7, z=5)
    ax.text(121.1, 63.25, "__init__", ha="center", va="center", family="monospace",
            fontsize=5.8, fontweight="bold", color=BLUE_DARK, zorder=6)
    rbox(129.8, 61.8, 8.8, 2.9, fc=BLUE_BG, ec=BLUE, lw=1.0, r=0.7, z=5)
    ax.text(134.2, 63.25, "add_course", ha="center", va="center", family="monospace",
            fontsize=5.6, fontweight="bold", color=BLUE_DARK, zorder=6)
    rbox(120.4, 55.8, 15.2, 3.0, fc=RED_BG, ec=RED, lw=1.25, r=0.7, z=5)
    ax.text(128.0, 57.3, "check_course_conflict*", ha="center", va="center", family="monospace",
            fontsize=5.35, fontweight="bold", color=RED, zorder=6)

    ortho_arrow([(125.2, 63.25), (129.6, 63.25)], col=PURPLE, ls="--", lw=1.1)
    ortho_arrow([(134.2, 61.8), (134.2, 60.2), (130.6, 60.2), (130.6, 59.0)], col=BLUE, lw=1.15)
    ax.text(136.0, 60.2, "E_c", ha="center", va="center", fontsize=5.6, fontweight="bold", color=BLUE, zorder=6)
    ortho_arrow([(121.1, 61.8), (118.8, 61.8), (118.8, 57.3), (120.2, 57.3)], col=PURPLE, ls="--", lw=1.1)

    rbox(116.7, 49.4, 10.7, 5.0, fc=BLUE_BG, ec=BLUE, lw=1.0, r=0.7, z=5)
    ax.text(122.05, 51.9, "|F|<=2 & AST OK\nLocal AST (D)", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=BLUE_DARK, zorder=6)
    rbox(128.2, 49.4, 10.7, 5.0, fc=PURPLE_BG, ec=PURPLE, lw=1.0, r=0.7, z=5)
    ax.text(133.55, 51.9, "|F|>2 / Syntax\nWhole-Class (B)", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=PURPLE, zorder=6)

    ortho_arrow([(112.8, 59.3), (114.4, 59.3)], col=PURPLE, lw=1.35)

    # =========================================================================
    # MODULE 3 (Bottom-Left): 3. Dual-Path Selective Repair & AST Splicing
    # =========================================================================
    pill_section(27.0, 6.2, 56.5, 31.8, "3. Dual-Path Selective Repair & AST Splicing",
                 ec=BLUE, bg="white", title_w=43.5, z=1)

    # Left sub-card: Context Routing to LLM Coder
    rbox(28.6, 8.0, 21.8, 26.8, fc=BLUE_BG, ec=BLUE_BD, lw=1.1, r=1.2, z=2)
    ax.text(39.5, 33.1, "Scope & Context Routing", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=SLATE, zorder=4)

    rbox(29.8, 24.8, 15.2, 6.6, fc="white", ec=BLUE, lw=1.1, r=0.8, z=4)
    ax.text(37.4, 29.6, "Arm D: Local AST", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=BLUE_DARK, zorder=5)
    ax.text(37.4, 26.9, "Callee-First m* +\nE_c/E_s Helpers + Diff", ha="center", va="center",
            fontsize=5.65, color=MUTED, zorder=5)

    rbox(29.8, 15.8, 15.2, 7.6, fc="white", ec=PURPLE, lw=1.1, r=0.8, z=4)
    ax.text(37.4, 21.8, "Fallback (within Arm D)", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=PURPLE, zorder=5)
    ax.text(37.4, 18.4, "If |F|>2 or AST/loc fails:\nWhole-class (C_full=2,048)\nParallel arms: B | E | F",
            ha="center", va="center", fontsize=5.35, color=MUTED, zorder=5)

    rbox(29.8, 9.2, 15.2, 5.2, fc=RED_BG, ec=RED, lw=1.0, r=0.8, z=4)
    ax.text(37.4, 11.8, "Cleaned Error Window\n(Recent 1-2 Rounds)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=RED, zorder=5)

    # LLM Coder icon badge
    rbox(45.8, 18.4, 4.0, 6.2, fc="white", ec=BLUE_DARK, lw=1.35, r=0.7, z=5)
    rbox(46.4, 21.7, 2.8, 2.1, fc=BLUE_DARK, ec=BLUE_DARK, lw=0.6, r=0.35, z=6)
    ax.text(47.8, 22.75, "</>", ha="center", va="center", family="monospace",
            fontsize=5.9, fontweight="bold", color="white", zorder=7)
    ax.text(47.8, 20.0, "LLM\nCoder", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=BLUE_DARK, zorder=6)

    ortho_arrow([(45.0, 28.1), (47.8, 28.1), (47.8, 24.8)], col=BLUE, lw=1.1)
    ortho_arrow([(45.0, 19.6), (45.6, 19.6)], col=PURPLE, lw=1.1)
    ortho_arrow([(45.0, 11.8), (47.8, 11.8), (47.8, 18.2)], col=RED, ls="--", lw=1.1)

    # Right sub-card: Surgical AST Splicing (Actual Code Window!)
    rbox(52.0, 8.0, 30.0, 26.8, fc="white", ec="#94A3B8", lw=1.15, r=1.2, z=3)
    ax.text(67.0, 33.1, "Surgical AST Splice  ->  Candidate C'", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=SLATE, zorder=5)

    rbox(53.1, 26.4, 27.8, 4.8, fc=GREEN_BG, ec=GREEN_BD, lw=0.85, r=0.6, z=4)
    ax.text(53.8, 29.8, "class Classroom:", ha="left", va="center",
            family="monospace", fontsize=5.6, fontweight="bold", color=BLUE_DARK, zorder=5)
    ax.text(53.8, 27.7, " def add_course(self, c): ... # untouched", ha="left", va="center",
            family="monospace", fontsize=5.35, color=GREEN_DARK, zorder=5)

    rbox(53.1, 16.8, 27.8, 8.6, fc=BLUE_BG, ec=BLUE, lw=1.35, r=0.7, z=4)
    ax.text(53.8, 24.0, " def check_course_conflict(self, c): # SPLICED", ha="left", va="center",
            family="monospace", fontsize=4.95, fontweight="bold", color=BLUE_DARK, zorder=5)
    ax.text(53.8, 21.7, "  for x in self.courses:", ha="left", va="center",
            family="monospace", fontsize=5.35, color=SLATE, zorder=5)
    ax.text(53.8, 19.6, "   if s1<=e2 and s2<=e1: return False", ha="left", va="center",
            family="monospace", fontsize=5.3, fontweight="bold", color=GREEN_DARK, zorder=5)
    ax.text(53.8, 17.7, "  return True  # Cap B_loc = 520 tok", ha="left", va="center",
            family="monospace", fontsize=5.25, color=MUTED, zorder=5)

    rbox(53.1, 11.8, 27.8, 4.0, fc=GREEN_BG, ec=GREEN_BD, lw=0.85, r=0.6, z=4)
    ax.text(53.8, 13.8, " def remove_course(self,c): ... # untouched", ha="left", va="center",
            family="monospace", fontsize=5.35, color=GREEN_DARK, zorder=5)

    rbox(53.1, 8.8, 27.8, 2.3, fc=GRAY_BG, ec=GRAY_BD, lw=0.8, r=0.5, z=4)
    ax.text(67.0, 9.95, "Non-target methods stay byte-identical (0 collateral edits)",
            ha="center", va="center", fontsize=5.15, fontweight="bold", color=SLATE, zorder=5)

    ortho_arrow([(49.8, 21.5), (51.8, 21.5)], col=BLUE, lw=1.45)

    # =========================================================================
    # MODULE 4 (Bottom-Right): 4. Monotonic Guard & Isolated Held-Out Scoring
    # =========================================================================
    pill_section(86.2, 6.2, 56.4, 31.8, "4. Monotonic Guard & Isolated Held-Out Scoring",
                 ec=GREEN, bg="white", title_w=46.0, z=1)

    # Left sub-card: Stage 1 Public Re-Exec & Monotonic Guard
    rbox(87.8, 8.0, 26.8, 26.8, fc=GREEN_BG, ec=GREEN_BD, lw=1.1, r=1.2, z=2)
    ax.text(101.2, 33.1, "Stage 1: Public Re-Exec & Guard", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=GREEN_DARK, zorder=4)
    rbox(89.0, 9.2, 24.4, 22.4, fc="white", ec="#BBF7D0", lw=0.95, r=0.9, z=3)
    ax.text(90.0, 30.0, "test_add_course ... PASS", ha="left", va="center",
            family="monospace", fontsize=5.65, color=GREEN_DARK, zorder=5)
    ax.text(90.0, 28.1, "test_conflict ..... PASS", ha="left", va="center",
            family="monospace", fontsize=5.65, fontweight="bold", color=GREEN_DARK, zorder=5)

    diamond(101.2, 22.6, 9.4, 3.6, "P_old ⊆ P_new\n& Progress?",
            fc="white", ec=SLATE, tc=SLATE, fs=6.1, z=5)

    rbox(90.1, 14.0, 22.2, 3.4, fc=GREEN_BG, ec=GREEN, lw=1.15, r=0.8, z=5)
    ax.text(101.2, 15.7, "Pass / Cap -> Freeze C_final", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=GREEN_DARK, zorder=6)

    rbox(90.1, 10.0, 22.2, 3.1, fc=RED_BG, ec=RED_BD, lw=0.95, r=0.7, z=5)
    ax.text(101.2, 11.55, "Regress -> Rollback C* | r < 2 Retry", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=RED, zorder=6)

    ortho_arrow([(101.2, 19.0), (101.2, 17.6)], col=GREEN, lw=1.25)

    # Physical Isolation Barrier between Stage 1 and Stage 2 inside Module 4
    ax.plot([116.0, 116.0], [8.2, 34.8], color=RED, ls=(0, (3.5, 2.0)), lw=1.55, zorder=5)
    ax.text(116.0, 28.0, "NO PRIVATE\nFEEDBACK", ha="center", va="center", rotation=90,
            fontsize=5.3, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.14", fc=RED_BG, ec=RED, lw=0.75), zorder=7)

    # Right sub-card: Stage 2 Independent One-Shot Private Scoring
    rbox(117.4, 8.0, 23.6, 26.8, fc="#F0FDFA", ec="#5EEAD4", lw=1.15, r=1.2, z=2)
    ax.text(129.2, 33.1, "Stage 2: Held-Out Eval", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="#0F766E", zorder=4)

    rbox(118.6, 25.8, 21.2, 5.2, fc=RED_BG, ec=RED, lw=1.0, r=0.7, z=4)
    ax.text(129.2, 28.4, "Unseen Private Suite T_priv\n(Method + Class Tests)", ha="center", va="center",
            fontsize=5.95, fontweight="bold", color=RED, zorder=5)

    rbox(118.6, 19.2, 21.2, 5.2, fc="white", ec="#0F766E", lw=1.0, r=0.7, z=4)
    ax.text(129.2, 21.8, "1. Verify draft_sha256 Parity\n2. Score C_final ONCE", ha="center", va="center",
            fontsize=5.95, fontweight="bold", color="#0F766E", zorder=5)

    rbox(118.6, 9.4, 21.2, 8.4, fc="white", ec="#64748B", lw=0.95, r=0.7, z=4)
    ax.text(129.2, 13.6, "3. Reported Metrics:\n• Final Class Pass Rate\n• Private Regressions\n• Exact API Tokens\n• McNemar p & 95% CI",
            ha="center", va="center", fontsize=5.85, color=SLATE, linespacing=1.24, zorder=5)

    ortho_arrow([(129.2, 25.8), (129.2, 24.6)], col=RED, lw=1.15)
    ortho_arrow([(129.2, 19.2), (129.2, 18.0)], col="#0F766E", lw=1.15)

    # =========================================================================
    # INTER-MODULE ROUTING ARROWS (clean channels, zero overlaps!)
    # =========================================================================
    # 1. Task Spec x -> Module 1 (Forward Flow)
    ortho_arrow([(22.6, 66.2), (26.8, 66.2)], col=BLUE, lw=1.55)

    # 2. Public Tests T_pub -> Module 4 (routed cleanly down x=25.5 & bottom bus y=1.5)
    ortho_arrow([(22.6, 51.1), (25.5, 51.1), (25.5, 1.5), (105.5, 1.5), (105.5, 7.8)],
                col=BLUE, lw=1.35)
    label_pill(64.0, 1.5, "Public Tests T_pub  ->  Isolated Verification (Stage 1 Only)",
               ec=BLUE, fc=BLUE_BG, tc=BLUE_DARK, fs=6.4)

    # 3. Module 1 (Public Fail) -> Module 2 (Diagnostics)
    ortho_arrow([(77.0, 52.0), (83.2, 52.0), (83.2, 62.2), (86.0, 62.2)], col=AMBER, lw=1.55)
    label_pill(83.2, 57.1, "Fail", ec=AMBER, fc=AMBER_BG, tc="#92400E", fs=6.6)

    # 4. Module 2 -> Module 3 (Scope Routing along clean channel y=41.5 -> drops at x=31.0 LEFT of Module 3 title pill!)
    ortho_arrow([(122.05, 49.4), (122.05, 41.5), (31.0, 41.5), (31.0, 35.0)], col=PURPLE, lw=1.5)
    label_pill(95.5, 41.5, "Arm D Routing: Local AST (|F|<=2) / Whole-Class Fallback  [Parallel Study 1: B, E, F]",
               ec=PURPLE, fc=PURPLE_BG, tc=PURPLE, fs=6.0)

    # 5. Module 1 (Early Stop Pass/Timeout) -> Stage 2 Freeze
    ortho_arrow([(62.05, 49.4), (62.05, 43.5), (144.3, 43.5), (144.3, 21.8), (140.0, 21.8)],
                col=GREEN, ls="--", lw=1.4)
    label_pill(73.5, 43.5, "Pass / Timeout -> Freeze C_0", ec=GREEN, fc=GREEN_BG, tc=GREEN_DARK, fs=6.3)

    # 6. Module 3 (Candidate C') -> Module 4 (Public Re-Exec)
    ortho_arrow([(82.0, 22.6), (88.8, 22.6)], col=BLUE, lw=1.55)
    label_pill(84.8, 25.4, "C'", ec=BLUE, fc=BLUE_BG, tc=BLUE_DARK, fs=6.7)

    # 7. Module 4 (Stage 1 Freeze C_final) -> Stage 2 (crosses isolation barrier cleanly below red label!)
    ortho_arrow([(112.3, 15.7), (116.8, 15.7), (116.8, 21.8), (118.4, 21.8)],
                col=GREEN, lw=1.55)

    # 8. Module 4 (Failure Feedback r < 2) -> Module 3 Sliding Error Window (clean dashed red bus at y=4.2!)
    ortho_arrow([(101.2, 10.0), (101.2, 4.2), (37.4, 4.2), (37.4, 9.0)],
                col=RED, ls="--", lw=1.45)
    label_pill(69.5, 4.2, "Failure Feedback (r < 2): Update Cleaned Error Window & Retry",
               ec=RED, fc=RED_BG, tc=RED, fs=6.35)

    save_all(fig, "fig1_selective_arch")


# =============================================================================
# Fig 2: Controlled Paired D vs B Outcomes & Per-Class Token Difference
# =============================================================================
def make_fig2_controlled_d_vs_b():
    d_dir = ROOT / "runs" / "controlled_tdd"
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15), sharey=True)
    rng = np.random.default_rng(42)

    panels = [
        ("local", "(a) Local Qwen2.5-Coder-7B (ClassEval-TDD, N=100)",
         "D vs B: +5.0 pp (5W/0L, p=0.0625)\nMean Tok: -613.8/cls (-24.5%) | 0 Reg."),
        ("qwen38", "(b) Cloud Qwen3.8-Flash (ClassEval-TDD, N=100)",
         "D vs B: -2.0 pp (2W/4L, p=0.6875)\nMean Tok: -457.2/cls (-19.5%) | 0 Reg."),
    ]
    cats = ["D-only\nPass", "B-only\nPass", "Both\nPass", "Both\nFail"]
    cat_colors = [C_TEAL, C_RED, C_BLUE, C_GRAY]

    for ax, (tag, title, badge) in zip(axes, panels):
        b = json.load(open(d_dir / f"{tag}_groupB_private_scored.json", encoding="utf-8"))
        dd = json.load(open(d_dir / f"{tag}_groupD_private_scored.json", encoding="utf-8"))
        buckets = {0: [], 1: [], 2: [], 3: []}
        for tid in sorted(b.keys()):
            bp, dp = b[tid]["private_passed"], dd[tid]["private_passed"]
            diff = int(dd[tid]["total_tokens"]) - int(b[tid]["total_tokens"])
            if dp and not bp:
                buckets[0].append(diff)
            elif bp and not dp:
                buckets[1].append(diff)
            elif dp and bp:
                buckets[2].append(diff)
            else:
                buckets[3].append(diff)

        ax.axhline(0, color="#445566", linestyle="--", linewidth=1.1, zorder=1)
        ax.axhspan(-3400, 0, color="#E6F6F2", alpha=0.35, zorder=0)

        for idx in range(4):
            vals = buckets[idx]
            if not vals:
                ax.text(idx, 120, "n=0", ha="center", va="bottom", fontsize=7.6, color="#7F8C8D", style="italic")
                continue
            xs = idx + rng.uniform(-0.18, 0.18, size=len(vals))
            ax.scatter(xs, vals, color=cat_colors[idx], s=26, alpha=0.82, edgecolor="white", linewidth=0.4, zorder=3)
            med = float(np.median(vals))
            ax.hlines(med, idx - 0.28, idx + 0.28, colors=C_DARK, linewidths=1.8, zorder=4)
            y_top = max(vals)
            y_lbl = max(y_top + 160, 180)
            med_str = "0" if abs(med) < 0.5 else f"{med:+.0f}"
            ax.text(idx, y_lbl, f"n={len(vals)}\nmed={med_str}",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=cat_colors[idx],
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

        ax.set_xticks(range(4))
        ax.set_xticklabels(cats, fontsize=8.4)
        ax.set_title(title, pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.32)
        ax.set_ylim(-3300, 1650)

    axes[0].set_ylabel("Per-Class Token Difference: D minus B (Negative = D Saves Tokens)")
    axes[0].text(0.02, 0.03, "Horizontal bar = category median", transform=axes[0].transAxes,
                 fontsize=7.8, color=C_DARK, style="italic", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.7, alpha=0.92))
    fig.tight_layout()
    save_all(fig, "fig2_controlled_d_vs_b")


# =============================================================================
# Fig 3: 4-Model x 3-Benchmark Cross-Model Final Pass Rate & Token Savings
# =============================================================================
def make_fig3_cross_model_pareto():
    models = [
        "Qwen2.5-Coder-7B\n(Local)",
        "Qwen3.8-Flash\n(Cloud)",
        "DeepSeek-V4.1-Flash\n(Cloud)",
        "Kimi K2.5\n(Cloud)",
    ]
    files = [
        ROOT / "reports/pareto_local_all3.csv",
        ROOT / "reports/pareto_qwen38_all3.csv",
        ROOT / "reports/pareto_deepseekv41_all3.csv",
        ROOT / "reports/pareto_kimi25_all3.csv",
    ]
    d_pass, c_pass, gains, tok_ratio, out_ratio = [], [], [], [], []
    for fp in files:
        rows = list(csv.DictReader(fp.open(encoding="utf-8")))
        macro = rows[-1]
        dp, cp = float(macro["direct_pct"]), float(macro["cascaded_pct"])
        dt, ct = float(macro["direct_tokens"]), float(macro["cascaded_tokens"])
        d_pass.append(dp); c_pass.append(cp); gains.append(float(macro["gain_pp"]))
        tok_ratio.append(100.0 * ct / dt)
        if "out_token_saved_pct" in macro and macro["out_token_saved_pct"] != "":
            out_ratio.append(100.0 - float(macro["out_token_saved_pct"]))
        else:
            ce_d = sum(int(r["completion_tokens"]) for r in csv.DictReader(open(ROOT / "runs/local/classeval_no_sysml.csv", encoding="utf8")))
            tdd_d = sum(int(r["completion_tokens"]) for r in csv.DictReader(open(ROOT / "runs/local/classevaltdd_no_sysml_scored.csv", encoding="utf8")))
            ce_c = sum(int(r["completion_tokens"]) for r in csv.DictReader(open(ROOT / "runs/local/classeval_cascaded.csv", encoding="utf8")))
            tdd_c = sum(int(r["completion_tokens"]) for r in csv.DictReader(open(ROOT / "runs/local/classevaltdd_cascaded_scored.csv", encoding="utf8")))
            out_ratio.append(100.0 * (ce_c + tdd_c) / (ce_d + tdd_d))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1.05, 1.0]})
    x = np.arange(len(models))
    w = 0.34

    ax1.bar(x - w/2, d_pass, w, label="Direct (First-Attempt)", color=C_GRAY, edgecolor="white", linewidth=0.6)
    ax1.bar(x + w/2, c_pass, w, label="Selective Cascaded (Final)", color=C_BLUE, edgecolor="white", linewidth=0.6)
    for i in range(len(models)):
        ax1.text(x[i] - w/2, d_pass[i] + 1.0, f"{d_pass[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#4A5568")
        ax1.text(x[i] + w/2, c_pass[i] + 1.0, f"{c_pass[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
        ax1.text(x[i] + w/2, c_pass[i] + 5.2, f"+{gains[i]:.2f} pp", ha="center", va="bottom", fontsize=7.2,
                 fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.14", fc="#E6F5F2", ec=C_TEAL, lw=0.6))
    ax1.set_xticks(x); ax1.set_xticklabels(models, fontsize=7.8)
    ax1.set_ylabel("Macro-Average Class Pass Rate (%)")
    ax1.set_ylim(0, 79)
    ax1.set_title("(a) Final Class Pass Rate Across 500 Tasks (3 Benchmarks)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    ax2.bar(x - w/2, tok_ratio, w, label="Total Tokens (% of Direct)", color=C_TEAL, edgecolor="white", linewidth=0.6)
    ax2.bar(x + w/2, out_ratio, w, label="Output Tokens (% of Direct)*", color="#48A9A6", alpha=0.85, hatch="//", edgecolor="white", linewidth=0.6)
    ax2.axhline(100.0, color=C_RED, linestyle="--", linewidth=1.35, label="Direct Budget (100%)")
    ax2.axhspan(0, 100, color="#E6F5F2", alpha=0.22, zorder=0)

    for i in range(len(models)):
        save_t = 100.0 - tok_ratio[i]
        y_lbl = max(tok_ratio[i] + 1.8, 102.5) if tok_ratio[i] > 90 else tok_ratio[i] + 1.8
        ax2.text(x[i] - w/2, y_lbl, f"{tok_ratio[i]:.1f}%\n({-save_t:+.1f}%)",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#16695C",
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.84))
        out_lbl = f"{out_ratio[i]:.1f}%\n(n=200*)" if i == 0 else f"{out_ratio[i]:.1f}%"
        ax2.text(x[i] + w/2, out_ratio[i] + 1.8, out_lbl,
                 ha="center", va="bottom", fontsize=7.0, color="#2C3E50")
    ax2.set_xticks(x); ax2.set_xticklabels(models, fontsize=7.9)
    ax2.set_ylabel("Relative Token Cost (% of Direct)")
    ax2.set_ylim(0, 128)
    ax2.set_title("(b) Aggregate Relative Token Consumption (Lower is Better)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax2.text(0.01, -0.20, "*Local 7B output ratio covers ClassEval + ClassEval-TDD (200 tasks).",
             transform=ax2.transAxes, fontsize=7.0, color="#555555", style="italic")

    fig.tight_layout()
    save_all(fig, "fig3_cross_model_pareto")


# =============================================================================
# Fig 4: Route Distribution & Cloud Token Composition (2,000 Tasks)
# =============================================================================
def make_fig4_routes_tokens():
    specs = [
        ("Qwen2.5-Coder-7B\n(Local)", [
            ROOT / "runs/local/classeval_cascaded.csv",
            ROOT / "runs/local/classevaltdd_cascaded_scored.csv",
            ROOT / "runs/local/classevalpro_cascaded.csv",
        ]),
        ("Qwen3.8-Flash\n(Cloud)", [
            ROOT / "runs/classeval/classeval_cascaded_qwen38.csv",
            ROOT / "runs/classevaltdd/classevaltdd_cascaded_qwen38.csv",
            ROOT / "runs/classevalpro/classevalpro_cascaded_qwen38.csv",
        ]),
        ("DeepSeek-V4.1-Flash\n(Cloud)", [
            ROOT / "runs/classeval/classeval_cascaded_deepseekv41.csv",
            ROOT / "runs/classevaltdd/classevaltdd_cascaded_deepseekv41.csv",
            ROOT / "runs/classevalpro/classevalpro_cascaded_deepseekv41.csv",
        ]),
        ("Kimi K2.5\n(Cloud)", [
            ROOT / "runs/classeval/classeval_cascaded_kimi25.csv",
            ROOT / "runs/classevaltdd/classevaltdd_cascaded_kimi25.csv",
            ROOT / "runs/classevalpro/classevalpro_cascaded_kimi25.csv",
        ]),
    ]
    route_cats = ["First-Attempt Pass", "Low-ROI Early Stop", "Local AST Repair", "SysML Escalation", "Whole-Class Fallback"]
    route_colors = [C_TEAL, "#B8C4CC", C_BLUE, C_PURPLE, "#E17055"]
    route_matrix = []
    for _, flist in specs:
        cnt = {c: 0 for c in route_cats}
        for fp in flist:
            for r in csv.DictReader(fp.open(encoding="utf-8")):
                rt = (r.get("route") or "").strip()
                if rt.startswith("fast_pass"):
                    cnt["First-Attempt Pass"] += 1
                elif rt == "early_stop_low_roi":
                    cnt["Low-ROI Early Stop"] += 1
                elif rt == "local_repair":
                    cnt["Local AST Repair"] += 1
                elif rt.startswith("escalated"):
                    cnt["SysML Escalation"] += 1
                else:
                    cnt["Whole-Class Fallback"] += 1
        tot = sum(cnt.values())
        route_matrix.append([100.0 * cnt[c] / tot for c in route_cats])
    route_matrix = np.array(route_matrix)

    cloud_models = ["Qwen3.8-Flash", "DeepSeek-V4.1-Flash", "Kimi K2.5"]
    cloud_tags = ["qwen38", "deepseekv41", "kimi25"]
    d_in, d_out, c_in, c_out, c_mod = [], [], [], [], []
    for tag in cloud_tags:
        di = do = ci = co = cm = 0
        for ds in ("classeval", "classevaltdd", "classevalpro"):
            for r in csv.DictReader(open(ROOT / f"runs/{ds}/{ds}_no_sysml_{tag}.csv", encoding="utf-8")):
                di += int(r["prompt_tokens"]); do += int(r["completion_tokens"])
            for r in csv.DictReader(open(ROOT / f"runs/{ds}/{ds}_cascaded_{tag}.csv", encoding="utf-8")):
                mt = int(r.get("model_tokens") or 0)
                pt, ct = int(r["prompt_tokens"]), int(r["completion_tokens"])
                cm += mt; ci += max(0, pt - int(mt * 0.72)); co += max(0, ct - int(mt * 0.28))
        d_in.append(di/1e3); d_out.append(do/1e3); c_in.append(ci/1e3); c_out.append(co/1e3); c_mod.append(cm/1e3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.65), gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(specs))
    left = np.zeros(len(specs))
    for j, cat in enumerate(route_cats):
        vals = route_matrix[:, j]
        ax1.barh(y, vals, left=left, height=0.55, color=route_colors[j], edgecolor="white", linewidth=0.6, label=cat)
        for i, v in enumerate(vals):
            if v >= 7.5:
                ax1.text(left[i] + v / 2, y[i], f"{v:.0f}%", ha="center", va="center",
                         fontsize=7.2, fontweight="bold", color=("white" if j != 1 else "#2C3E50"))
        left += vals
    ax1.set_yticks(y); ax1.set_yticklabels([s[0] for s in specs], fontsize=8.2)
    ax1.invert_yaxis(); ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of 500 Benchmark Tasks (%)")
    ax1.set_title("(a) Terminal Execution Route Distribution")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=3, frameon=False, fontsize=8.1)

    x = np.arange(len(cloud_models)); w = 0.34
    ax2.bar(x - w/2, d_in, w, color="#95A5A6", edgecolor="white", lw=0.5, label="Direct: Input")
    ax2.bar(x - w/2, d_out, w, bottom=d_in, color="#5D6D7E", edgecolor="white", lw=0.5, label="Direct: Output")
    ax2.bar(x + w/2, c_in, w, color="#5DADE2", edgecolor="white", lw=0.5, label="Cascaded: Code Input")
    ax2.bar(x + w/2, c_out, w, bottom=c_in, color=C_BLUE, edgecolor="white", lw=0.5, label="Cascaded: Code Output")
    ax2.bar(x + w/2, c_mod, w, bottom=np.array(c_in)+np.array(c_out), color=C_PURPLE, edgecolor="white", lw=0.5, label="Cascaded: SysML")
    for i in range(len(cloud_models)):
        dt = d_in[i] + d_out[i]; ct = c_in[i] + c_out[i] + c_mod[i]; sv = 100.0 * (1.0 - ct / dt)
        ax2.text(x[i] - w/2, dt + 22, f"{dt:.0f}k", ha="center", va="bottom", fontsize=7.2, color="#4A5568")
        ax2.text(x[i] + w/2, ct + 22, f"{ct:.0f}k\n(-{sv:.1f}%)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE)
    ax2.set_xticks(x); ax2.set_xticklabels(cloud_models, fontsize=8.2)
    ax2.set_ylabel("Total Tokens Across 500 Tasks (Thousands)")
    ax2.set_ylim(0, 1420)
    ax2.set_title("(b) Cloud Token Composition (3 Cloud Models Only)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, frameon=False, fontsize=8.1)

    fig.tight_layout()
    save_all(fig, "fig4_routes_tokens")


# =============================================================================
# Fig 5: Strategy Trade-off Pareto Frontier (ClassEval, Qwen3.8-Flash)
# =============================================================================
def make_fig5_ablation_frontier():
    rows = list(csv.DictReader(open(ROOT / "reports/ablation_ch4_qwen38_classeval.csv", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(7.6, 4.25))

    direct_tok = float(rows[0]["total_tokens"]) / 1000.0
    direct_pass = float(rows[0]["pass_pct"])

    ax.axvspan(108, direct_tok, ymin=(direct_pass - 41.0) / (59.0 - 41.0), ymax=1.0,
               color="#D4EFEA", alpha=0.45, zorder=0)
    ax.text(110.2, 58.1, "Strict Pareto Dominance\n(Higher Pass & Fewer Tokens)",
            fontsize=8.2, fontweight="bold", color="#146356", va="top")

    ax.axvline(direct_tok, color=C_GRAY, linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(direct_pass, color=C_GRAY, linestyle="--", linewidth=1.2, zorder=1)

    # Numbered markers for high legibility at print size (zero tiny labels!)
    ordered = [
        ("Cascaded (Full)",             "1", C_BLUE,    "o",  (  0, -17), "1. Cascaded Light (51%, 126.4k)"),
        ("w/o Dynamic SysML (R1-R2)",   "2", C_TEAL,    "D",  ( -2,  14), "2. R1-R2 Trunc. Est. (51%, 123.7k)*"),
        ("w/o Gate 2 Early-Stop",       "3", C_AMBER,   "o",  (  0, -17), "3. w/o Gate 2 Early-Stop (52%, 142.9k)"),
        ("Tier-2 w/o SysML",            "4", "#1F8A70", "s",  (  0,  14), "4. Tier-2 w/o SysML (54%, 143.5k)"),
        ("Tier-2 Full (Dynamic SysML)", "5", "#0B4F6C", "*",  (  0,  15), "5. Tier-2 Dynamic SysML (55%, 162.4k)"),
        ("w/o Method-Level AST",        "6", C_PURPLE,  "^",  (  8, -14), "6. w/o Method-Level AST (54%, 165.2k)"),
        ("Direct (no_sysml)",           "7", C_GRAY,    "s",  ( 10,  -4), "7. Direct Baseline (44%, 170.6k)"),
        ("w/o Compaction",              "8", C_RED,     "v",  (  0, -17), "8. w/o Compaction (55%, 205.2k)"),
    ]
    by_name = {r["variant"]: r for r in rows}

    # Solid non-dominated frontier connects executed runs only
    frontier_names = ["Cascaded (Full)", "Tier-2 w/o SysML", "Tier-2 Full (Dynamic SysML)"]
    fx = [float(by_name[nm]["total_tokens"]) / 1000.0 for nm in frontier_names]
    fy = [float(by_name[nm]["pass_pct"]) for nm in frontier_names]
    ax.plot(fx, fy, color=C_BLUE, linestyle="-", linewidth=2.0, alpha=0.8, zorder=2,
            label="Executed Non-Dominated Frontier")

    handles = []
    for nm, num, col, mk, (dx, dy), legend_txt in ordered:
        r = by_name[nm]
        tx, ty = float(r["total_tokens"]) / 1000.0, float(r["pass_pct"])
        if nm == "w/o Dynamic SysML (R1-R2)":
            h = ax.scatter(tx, ty, marker=mk, facecolors="white", edgecolors=col,
                           s=115, linewidth=2.0, zorder=4, label=legend_txt)
        else:
            sz = 230 if mk == "*" else 115
            h = ax.scatter(tx, ty, marker=mk, color=col, s=sz,
                           edgecolor="white", linewidth=1.0, zorder=4, label=legend_txt)
        ax.annotate(num, (tx, ty), xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color=col,
                    bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=col, lw=0.9, alpha=0.95),
                    zorder=5)
        handles.append(h)

    ax.set_xlabel("Total Token Consumption on ClassEval (Thousands)", fontsize=9.8)
    ax.set_ylabel("Final Class Pass Rate (%)", fontsize=9.8)
    ax.set_title("Strategy Trade-Off Frontier on ClassEval (Qwen3.8-Flash, N=100)", fontsize=10.6, fontweight="bold")
    ax.set_xlim(108, 218); ax.set_ylim(41, 59)
    ax.tick_params(labelsize=8.8)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True,
              facecolor="white", edgecolor="#CBD5E1", fontsize=8.2, labelspacing=0.65,
              title="Strategy Variants (*Post-hoc Est.)", title_fontsize=8.3)
    fig.tight_layout()
    save_all(fig, "fig5_ablation_frontier")


if __name__ == "__main__":
    make_fig1_arch()
    make_fig2_controlled_d_vs_b()
    make_fig3_cross_model_pareto()
    make_fig4_routes_tokens()
    make_fig5_ablation_frontier()
    print("All 5 IST figures generated in PDF + SVG + PNG.")
