"""Business case for the capstone report (Chapter 1): cost-benefit, ROI, NPV, payback and break-even for a hypothetical
mid-sized Indian SVOD platform ("Platform X") adopting the recommender built in this project.

    python scripts/capstone_business_case.py      # -> reports/capstone/business_case.json and two charts (600 dpi)

Every input is either a cited public figure, a number measured in this project, or a labelled ASSUMPTION.
Nothing here is a forecast for a real company; it shows the scale of the economics and how sensitive they are.

Retention model. Platform X has a steady paid base N with monthly churn c, so it must win I = N * c new subscribers a
month to stay level. Better recommendations lower churn to c - d from month 1 while acquisition stays at I. The base then
follows S[t+1] = S[t] * (1 - (c - d)) + I, and the extra revenue in a month is (S[t] - N) * monthly ARPU."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "capstone"
FIG = OUT / "figures"
BLUE, ORANGE, GREY, GREEN, RED = "#2f6db5", "#e08a2c", "#9a9a9a", "#3a9a5b", "#c0392b"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

CR = 1e7  # one crore
LAKH = 1e5

# ---- cited inputs ----
VIDEO_SUB_REVENUE_2025 = 148e9      # INR, video OTT subscription revenue 2025 (FICCI-EY, 2026)
PAID_VIDEO_SUBS_2025 = 216e6        # paid video OTT subscriptions 2025 (FICCI-EY, 2026)

# ---- measured in this project ----
SERVING_USD_PER_MILLION = 2.90      # precomputed mode, AWS Lambda + DynamoDB (Module 9 latency study)

# ---- ASSUMPTIONS (labelled in the report) ----
A = {
    "paid_subscriptions": 15e6,     # sized so subscription revenue is about Rs 1,000 crore, the band of ZEE5 and SonyLIV
    "monthly_churn": 0.06,          # base case; sensitivity 0.04 to 0.08
    "churn_reduction_pp": {"conservative": 0.05, "base": 0.15, "optimistic": 0.30},  # percentage points per month
    "daily_active_share": 0.40,     # share of paid subscriptions that open the app on a given day
    "home_loads_per_day": 3,
    "usd_inr": 92.77,                # XE mid-market rate, 10 December 2026
    "other_cloud_inr_per_month": 5 * LAKH,     # production vector database, feature store, logging, monitoring, retraining compute
    "build_fte": 5, "build_months": 6,          # two ML engineers, a data engineer, a backend engineer, half a product manager and half an analyst
    "run_fte": 3,                                # upkeep, retraining, monitoring and ongoing experiments after launch
    "cost_per_fte_month_inr": 3.0 * LAKH,       # average cost to company (about Rs 36 lakh a year)
    "experimentation_one_time_inr": 50 * LAKH,  # app and UI integration, A/B testing set-up and analysis
    "discount_rate_year": 0.12,
    "horizon_months": 36,
}


def monthly_arpu():
    return VIDEO_SUB_REVENUE_2025 / PAID_VIDEO_SUBS_2025 / 12


def extra_revenue_by_month(n, churn, reduction_pp, months):
    """Extra subscription revenue (INR) in each month from a lower churn rate, starting at month 1."""
    inflow, c_new, s, out = n * churn, churn - reduction_pp / 100, n, []
    for _ in range(months):
        s = s * (1 - c_new) + inflow
        out.append((s - n) * monthly_arpu())
    return out


def cost_by_month(months):
    a = A
    requests = a["paid_subscriptions"] * a["daily_active_share"] * a["home_loads_per_day"] * 30
    serving = requests / 1e6 * SERVING_USD_PER_MILLION * a["usd_inr"]
    cloud = serving + a["other_cloud_inr_per_month"]
    out = []
    for m in range(1, months + 1):
        people = (a["build_fte"] if m <= a["build_months"] else a["run_fte"]) * a["cost_per_fte_month_inr"]
        one_time = a["experimentation_one_time_inr"] if m == a["build_months"] else 0
        run_cloud = cloud if m > a["build_months"] else 0
        out.append(people + one_time + run_cloud)
    return out, requests, serving


def npv(flows, rate_year):
    r = (1 + rate_year) ** (1 / 12) - 1
    return sum(f / (1 + r) ** (i + 1) for i, f in enumerate(flows))


def analyse():
    a, months = A, A["horizon_months"]
    costs, requests, serving = cost_by_month(months)
    year1_cost = sum(costs[:12])
    total_cost = sum(costs)
    res = {"inputs": {**{k: v for k, v in a.items()}, "monthly_arpu_inr": round(monthly_arpu(), 2),
                      "annual_arpu_inr": round(monthly_arpu() * 12, 1), "serving_usd_per_million": SERVING_USD_PER_MILLION},
           "costs": {"requests_per_month": requests, "serving_inr_per_month": round(serving),
                     "cloud_inr_per_month": round(serving + a["other_cloud_inr_per_month"]),
                     "build_people_inr": a["build_fte"] * a["build_months"] * a["cost_per_fte_month_inr"],
                     "run_people_inr_per_year": a["run_fte"] * 12 * a["cost_per_fte_month_inr"],
                     "year1_inr": round(year1_cost), "three_year_inr": round(total_cost)},
           "subscription_revenue_inr_per_year": round(a["paid_subscriptions"] * monthly_arpu() * 12),
           "scenarios": {}}
    for name, d in a["churn_reduction_pp"].items():
        # benefits only start once the system is live (after the build months)
        live = extra_revenue_by_month(a["paid_subscriptions"], a["monthly_churn"], d, months - a["build_months"])
        benefit = [0.0] * a["build_months"] + live
        net = [b - c for b, c in zip(benefit, costs)]
        cum, payback = 0.0, None
        for i, f in enumerate(net):
            cum += f
            if payback is None and cum > 0:
                payback = i + 1
        res["scenarios"][name] = {
            "churn_reduction_pp": d,
            "year1_benefit_inr": round(sum(benefit[:12])), "three_year_benefit_inr": round(sum(benefit)),
            "three_year_net_inr": round(sum(net)), "three_year_roi_pct": round(100 * (sum(benefit) - total_cost) / total_cost, 1),
            "npv_inr": round(npv(net, a["discount_rate_year"])), "payback_month": payback,
            "cumulative_net_cr": [round(sum(net[:i + 1]) / CR, 3) for i in range(months)],
        }
    # break-even churn reduction over three years, and its sensitivity to the base churn rate
    def three_year_benefit(d, churn):
        return sum(extra_revenue_by_month(a["paid_subscriptions"], churn, d, months - a["build_months"]))
    res["break_even_pp"] = {}
    for churn in (0.04, 0.06, 0.08):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if three_year_benefit(mid, churn) < total_cost else (lo, mid)
        res["break_even_pp"][f"churn_{int(churn * 100)}pct"] = round(hi, 4)
    res["sensitivity_base_scenario"] = {}
    for churn in (0.04, 0.06, 0.08):
        b = three_year_benefit(a["churn_reduction_pp"]["base"], churn)
        res["sensitivity_base_scenario"][f"churn_{int(churn * 100)}pct"] = {
            "three_year_benefit_cr": round(b / CR, 2), "roi_pct": round(100 * (b - total_cost) / total_cost, 1)}
    return res


def chart_cumulative(res):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    months = list(range(1, A["horizon_months"] + 1))
    for name, color in (("optimistic", GREEN), ("base", BLUE), ("conservative", ORANGE)):
        s = res["scenarios"][name]
        ax.plot(months, s["cumulative_net_cr"], color=color, lw=2,
                label=f"{name.capitalize()} ({s['churn_reduction_pp']:.2f} pp lower monthly churn)")
    ax.axhline(0, color=GREY, lw=1)
    ax.axvline(A["build_months"] + 0.5, color=GREY, lw=1, ls="--")
    ax.text(A["build_months"] + 0.8, ax.get_ylim()[1] * 0.25, "system goes live", fontsize=8.5, color="#555555")
    ax.set_xlabel("Month")
    ax.set_ylabel("Cumulative net benefit (Rs crore)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.2, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "chart1_2_cumulative_net.png", dpi=600)
    plt.close(fig)


def chart_cost_vs_revenue(res):
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    items = [("Subscription revenue of Platform X, per year", res["subscription_revenue_inr_per_year"] / CR, GREY),
             ("Extra revenue, base scenario, year 2", 0.0, BLUE),
             ("Recommender cost, year 2 (people and cloud)", (res["costs"]["run_people_inr_per_year"] + 12 * res["costs"]["cloud_inr_per_month"]) / CR, ORANGE)]
    base = res["scenarios"]["base"]
    items[1] = ("Extra revenue, base scenario, year 2", base["year2_benefit_inr"] / CR, BLUE)
    for i, (label, val, color) in enumerate(items):
        ax.barh(i, val, color=color, height=0.55)
        ax.text(val * 1.15, i, f"Rs {val:,.1f} crore", va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([x[0] for x in items], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Rs crore (log scale)")
    ax.set_xlim(0.5, items[0][1] * 12)
    fig.tight_layout()
    fig.savefig(FIG / "chart1_1_cost_vs_revenue.png", dpi=600)
    plt.close(fig)


RISKS = [  # id, short name, likelihood 1-5, impact 1-5 (scores explained in Table 1.7 of the report)
    ("R1", "Offline gain not seen online", 4, 4),
    ("R2", "Privacy and DPDP Act compliance", 3, 5),
    ("R3", "Popularity bias narrows the catalogue", 3, 3),
    ("R4", "Cold start for new users and titles", 4, 3),
    ("R5", "Slow responses at peak load", 3, 3),
    ("R6", "Model drift as tastes change", 4, 3),
    ("R7", "Cloud cost overrun", 2, 2),
    ("R8", "Vendor lock-in", 2, 3),
    ("R9", "Skills gap or key-person loss", 3, 3),
    ("R10", "Simulated context taken as real", 3, 2),
]


def figure_risk_heatmap():
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    grid = np.array([[l * i for l in range(1, 6)] for i in range(1, 6)])
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(["#d9ead3", "#fff2cc", "#fce5cd", "#f4cccc"])
    norm = BoundaryNorm([0, 5, 10, 15, 26], cmap.N)
    ax.imshow(grid, origin="lower", cmap=cmap, norm=norm, extent=(0.5, 5.5, 0.5, 5.5))
    cells = {}
    for rid, _, l, i in RISKS:
        cells.setdefault((l, i), []).append(rid)
    for (l, i), ids in cells.items():
        ax.text(l, i, "\n".join(ids), ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(1, 6))
    ax.set_yticks(range(1, 6))
    ax.set_xticklabels(["1\nRare", "2\nUnlikely", "3\nPossible", "4\nLikely", "5\nAlmost\ncertain"], fontsize=8.5)
    ax.set_yticklabels(["1 Minor", "2 Low", "3 Moderate", "4 High", "5 Severe"], fontsize=8.5)
    ax.set_xlabel("Likelihood")
    ax.set_ylabel("Impact")
    for x in np.arange(0.5, 6, 1):
        ax.axhline(x, color="white", lw=2)
        ax.axvline(x, color="white", lw=2)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_1_risk_heatmap.png", dpi=600)
    plt.close(fig)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    res = analyse()
    # year-2 benefit for the chart and the text
    for name, d in A["churn_reduction_pp"].items():
        live = extra_revenue_by_month(A["paid_subscriptions"], A["monthly_churn"], d, A["horizon_months"] - A["build_months"])
        benefit = [0.0] * A["build_months"] + live
        res["scenarios"][name]["year2_benefit_inr"] = round(sum(benefit[12:24]))
    chart_cumulative(res)
    chart_cost_vs_revenue(res)
    figure_risk_heatmap()
    (OUT / "business_case.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "scenarios"}, indent=1))
    for name, s in res["scenarios"].items():
        print(name, {k: v for k, v in s.items() if k != "cumulative_net_cr"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
