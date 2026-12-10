"""Diagrams for the capstone report (600 dpi). Data charts live in the script that computes their numbers
(for example capstone_business_case.py); this file holds drawings that carry no computed data.

    python scripts/capstone_figures.py            # all
    python scripts/capstone_figures.py fig2_1     # one
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "capstone" / "figures"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
BLUE, ORANGE, GREEN, GREY, PURPLE = "#dbe8f6", "#fbe5cf", "#dcefe0", "#ececec", "#e9e0f3"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#555555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10, lw=0.9, color="#444444", ls=ls))


def fig2_1():
    """Conceptual framework: inputs -> recommender stages -> offline outcomes -> business KPIs, with moderating factors."""
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    cols = [(0.1, "INPUTS"), (2.65, "RECOMMENDER STAGES"), (5.25, "MEASURED OUTCOMES"), (7.8, "BUSINESS KPIs")]
    for x, t in cols:
        ax.text(x + 1.0, 5.95, t, ha="center", fontsize=9, fontweight="bold")
    inputs = ["User history\n(past likes)", "Title content\n(TMDB descriptions)", "Real-time context\n(hour, day, session,\ndevice: simulated)", "New releases\n(no history yet)"]
    stages = ["Candidate generation\ntwo-tower + SBERT\n(RQ1)", "Ranking\nXGBoost + NCF score\n(RQ1)", "Context features\nin the ranker\n(RQ2)", "UCB bandit for\nreserved slots\n(RQ3)"]
    outs = ["Ranking quality\nNDCG@10, Recall@20", "Catalogue reach\nRecall@200", "Likes per 1,000\nnew-release impressions", "Latency and\ncost per request"]
    kpis = ["Viewing from\nthe first screen", "Retention\n(lower churn)", "Return on content\nspend", "Cost to serve\nand ROI"]
    ys = [4.55, 3.3, 2.05, 0.8]
    h = 1.0
    for i, y in enumerate(ys):
        box(ax, 0.1, y, 2.0, h, inputs[i], GREY)
        box(ax, 2.65, y, 2.0, h, stages[i], BLUE)
        box(ax, 5.25, y, 2.0, h, outs[i], GREEN)
        box(ax, 7.8, y, 2.0, h, kpis[i], ORANGE)
    # inputs -> stages
    for a, b in ((0, 0), (1, 0), (0, 1), (2, 2), (3, 3), (1, 3)):
        arrow(ax, 2.1, ys[a] + h / 2, 2.65, ys[b] + h / 2)
    # stages -> outcomes
    for a, b in ((0, 1), (1, 0), (2, 0), (3, 2), (1, 3), (0, 3)):
        arrow(ax, 4.65, ys[a] + h / 2, 5.25, ys[b] + h / 2)
    # outcomes -> KPIs (dashed into retention: assumed link, needs an A/B test)
    for a, b, ls in ((0, 0, "-"), (1, 0, "-"), (0, 1, "--"), (2, 2, "-"), (3, 3, "-")):
        arrow(ax, 7.25, ys[a] + h / 2, 7.8, ys[b] + h / 2, ls=ls)
    ax.text(5.0, 0.28, "Moderating factors: offline-to-online gap (dashed links need a live A/B test), popularity bias, cold start, data privacy (DPDP Act, 2023)",
            ha="center", fontsize=8, style="italic", bbox=dict(fc=PURPLE, ec="#777777", lw=0.6, boxstyle="round,pad=0.3"))
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2_1_conceptual_framework.png", dpi=600)
    plt.close(fig)


def _tweak(name, fig):
    """Layout fixes needed because the serif font is wider than the original sans-serif one."""
    ax = fig.axes[0]
    if name == "fig5_3":  # legend sat on the popularity value label
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=8.5)
    if name == "fig5_4":  # long title was clipped on the right
        for loc in ("left", "center", "right"):
            if ax.get_title(loc=loc):
                ax.set_title("SIMULATION, NOT AN A/B TEST: 761 new releases (5+ ratings), 43,064 real session starts",
                             loc=loc, fontsize=8.5, color=ax.title.get_color() if loc == "center" else "#c0392b")
    if name == "fig5_6":  # "chosen" note sat under the legend
        for t in ax.texts:
            if "chosen" in t.get_text():
                t.set_position((t.get_position()[0], 97.5))
    fig.tight_layout()


def _reuse(name, out):
    """Redraw a diagram from the earlier project report (scripts/make_report_figures.py) at 600 dpi, in this report's serif font.
    Those functions draw only fixed dates, shares and labels taken from committed reports; nothing is recomputed."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_report_figures as old
    plt.rcParams.update({"font.family": "DejaVu Serif"})
    fig = old.FIGURES[name][0]()
    _tweak(name, fig)
    fig.savefig(FIG / out, dpi=600)
    plt.close(fig)


FIGS = {"fig2_1": fig2_1,
        "fig3_1": lambda: _reuse("fig3_1", "fig3_1_splits.png"),
        "fig3_2": lambda: _reuse("fig4_1", "fig3_2_architecture.png"),
        "fig3_3": lambda: _reuse("fig4_2", "fig3_3_funnel.png"),
        "chart4_1": lambda: _reuse("fig5_1", "chart4_1_headline.png"),
        "chart4_2": lambda: _reuse("fig5_3", "chart4_2_retrieval.png"),
        "chart4_3": lambda: _reuse("fig5_2", "chart4_3_reranking.png"),
        "chart4_4": lambda: _reuse("fig5_4", "chart4_4_bandit.png"),
        "chart4_5": lambda: _reuse("fig5_5", "chart4_5_latency.png"),
        "chart4_6": lambda: _reuse("fig5_6", "chart4_6_search_levels.png")}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
        print("wrote", name)
