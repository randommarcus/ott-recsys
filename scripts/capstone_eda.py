"""Exploratory data analysis for Chapter 3 of the capstone report (charts at 600 dpi + a JSON of every number quoted).

    python scripts/capstone_eda.py      # -> reports/capstone/figures/chart3_*.png and reports/capstone/eda.json

Reads ONLY the development portion of the 20,000-user sample: train.parquet and val.parquet of the calendar split
(ratings up to 28 March 2017, 85% of the sample), plus the movie metadata. The test period is never opened here, so
the description of the data cannot leak into any modelling decision. No model is trained."""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "ml-25m_u20000_s42"
FIG = ROOT / "reports" / "capstone" / "figures"
OUT = ROOT / "reports" / "capstone" / "eda.json"
BLUE, ORANGE, GREY, GREEN, RED = "#2f6db5", "#e08a2c", "#9a9a9a", "#3a9a5b", "#c0392b"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load():
    r = pd.concat([pd.read_parquet(DATA / f"{p}.parquet") for p in ("train", "val")], ignore_index=True)
    movies = pd.read_parquet(DATA / "movies.parquet")
    texts = pd.read_parquet(DATA / "item_texts.parquet")
    return r, movies, texts


def release_year(title: str):
    m = re.search(r"\((\d{4})\)\s*$", str(title).strip())
    return int(m.group(1)) if m else np.nan


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=600)
    plt.close(fig)
    print("wrote", f"reports/capstone/figures/{name}")


def analyse(r, movies, texts):
    out = {"scope": "development portion: calendar-split train + validation, ratings up to 2017-03-28"}
    out["ratings"] = int(len(r))
    out["users"] = int(r["user_id"].nunique())
    out["movies_rated"] = int(r["item_id"].nunique())
    out["date_min"], out["date_max"] = str(r["ts"].min().date()), str(r["ts"].max().date())
    out["like_share"] = round(float(r["label"].mean()), 4)
    out["mean_rating"] = round(float(r["rating"].mean()), 3)

    # per year
    yr = r.groupby(r["ts"].dt.year).agg(n=("label", "size"), like=("label", "mean"))
    out["by_year"] = {int(k): [int(v.n), round(float(v.like), 3)] for k, v in yr.iterrows()}

    # rating distribution
    out["rating_dist"] = {str(k): int(v) for k, v in r["rating"].value_counts().sort_index().items()}

    # long tail
    per_movie = r.groupby("item_id").size().sort_values(ascending=False)
    cum = per_movie.cumsum() / per_movie.sum()
    n = len(per_movie)
    out["tail"] = {
        "top1pct_share": round(float(cum.iloc[int(n * 0.01) - 1]), 3),
        "top10pct_share": round(float(cum.iloc[int(n * 0.10) - 1]), 3),
        "top20pct_share": round(float(cum.iloc[int(n * 0.20) - 1]), 3),
        "bottom50pct_share": round(float(1 - cum.iloc[int(n * 0.50) - 1]), 4),
        "movies_with_le5": int((per_movie <= 5).sum()), "movies_with_1": int((per_movie == 1).sum()),
        "median_per_movie": float(per_movie.median()), "max_per_movie": int(per_movie.max()),
    }
    lk = r[r["label"] == 1].groupby("item_id").size().sort_values(ascending=False)
    out["tail"]["top100_like_share"] = round(float(lk.iloc[:100].sum() / lk.sum()), 3)

    # users
    per_user = r.groupby("user_id").size()
    out["users_stats"] = {"median": float(per_user.median()), "mean": round(float(per_user.mean()), 1), "max": int(per_user.max()),
                          "p90": float(per_user.quantile(0.9))}
    top10u = per_user.sort_values(ascending=False)
    out["users_stats"]["top10pct_user_share"] = round(float(top10u.iloc[: int(len(top10u) * 0.1)].sum() / top10u.sum()), 3)
    ul = r.groupby("user_id")["label"].mean()
    out["users_stats"]["user_like_rate_p10_p90"] = [round(float(ul.quantile(0.1)), 3), round(float(ul.quantile(0.9)), 3)]

    # genres (a movie counts once in each of its genres)
    g = movies[["movieId", "genres"]].rename(columns={"movieId": "item_id"})
    rg = r[["item_id", "label"]].merge(g, on="item_id", how="left")
    rg["genres"] = rg["genres"].fillna("(no genres listed)").str.split("|")
    rg = rg.explode("genres")
    gs = rg.groupby("genres").agg(n=("label", "size"), like=("label", "mean")).sort_values("n", ascending=False)
    gs = gs[gs.index != "(no genres listed)"]
    out["genres"] = {k: [int(v.n), round(float(v.like), 3)] for k, v in gs.iterrows()}

    # time context
    out["hour_share"] = {int(k): round(float(v), 4) for k, v in r["hour"].value_counts(normalize=True).sort_index().items()}
    out["hour_like"] = {int(k): round(float(v), 4) for k, v in r.groupby("hour")["label"].mean().items()}
    out["dow_share"] = {DAYS[int(k)]: round(float(v), 4) for k, v in r["dow"].value_counts(normalize=True).sort_index().items()}

    # sessions (30-minute gap, already computed in the processed data)
    sess = r.groupby(["user_id", "session_id"]).size()
    out["sessions"] = {"count": int(len(sess)), "median_len": float(sess.median()), "mean_len": round(float(sess.mean()), 1),
                       "single_item_share": round(float((sess == 1).mean()), 3),
                       "ratings_in_sessions_ge20": round(float(sess[sess >= 20].sum() / sess.sum()), 3),
                       "burst_share": round(float(r["in_burst"].mean()), 3)}
    bins = [1, 2, 5, 10, 20, 50, 100, 10 ** 9]
    labels = ["1", "2-4", "5-9", "10-19", "20-49", "50-99", "100+"]
    cut = pd.cut(sess, bins=bins, right=False, labels=labels)
    out["session_len_bins"] = {"sessions": {k: int(v) for k, v in cut.value_counts().reindex(labels).items()},
                               "ratings": {k: int(v) for k, v in sess.groupby(cut, observed=False).sum().reindex(labels).items()}}

    # age of a movie when it was rated (release year from the title)
    m = movies[["movieId", "title"]].rename(columns={"movieId": "item_id"})
    m["year"] = m["title"].map(release_year)
    ra = r[["item_id", "ts", "label"]].merge(m[["item_id", "year"]], on="item_id", how="left").dropna(subset=["year"])
    ra["age"] = ra["ts"].dt.year - ra["year"]
    bins_a = [-10, 1, 3, 6, 11, 21, 200]
    lab_a = ["0 (same year)", "1-2", "3-5", "6-10", "11-20", "21+"]
    ra["band"] = pd.cut(ra["age"], bins=bins_a, right=False, labels=lab_a)
    ab = ra.groupby("band", observed=False).agg(n=("label", "size"), like=("label", "mean"))
    out["age_bands"] = {k: [int(v.n), round(float(v.like), 3)] for k, v in ab.iterrows()}
    out["age_share_le1"] = round(float((ra["age"] <= 1).mean()), 3)
    out["age_median"] = float(ra["age"].median())
    out["movies_without_year"] = int(m["year"].isna().sum())

    # content text
    t = texts["text"].str.len()
    out["text"] = {"movies": int(len(texts)), "median_chars": float(t.median()),
                   "sources": {k: int(v) for k, v in texts["source"].value_counts().items()},
                   "has_keywords": int(texts["has_keywords"].sum()), "has_tags": int(texts["has_tags"].sum())}
    return out


def charts(r, movies, e):
    # 3.1 ratings per year
    yr = e["by_year"]
    ys = sorted(yr)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(ys, [yr[y][0] / 1000 for y in ys], color=BLUE)
    ax.set_ylabel("ratings (thousands)")
    ax.set_xlabel("year (2017: January to March only)")
    ax.set_xticks(ys[::2])
    ax.tick_params(axis="x", labelsize=8.5)
    save(fig, "chart3_1_ratings_per_year.png")

    # 3.2 rating distribution
    rd = e["rating_dist"]
    ks = list(rd)
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.bar(ks, [rd[k] / 1000 for k in ks], color=[GREEN if float(k) >= 4 else GREY for k in ks])
    ax.set_xlabel("star rating (green = counted as a like)")
    ax.set_ylabel("ratings (thousands)")
    save(fig, "chart3_2_rating_distribution.png")

    # 3.3 long tail (Lorenz-style curve)
    per_movie = r.groupby("item_id").size().sort_values(ascending=False).to_numpy()
    x = np.arange(1, len(per_movie) + 1) / len(per_movie) * 100
    y = per_movie.cumsum() / per_movie.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(x, y, color=BLUE, lw=2)
    ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1)
    ax.text(52, 40, "if every movie were rated equally often", color="#555555", fontsize=8.5, rotation=17)
    for pct, key in ((1, "top1pct_share"), (10, "top10pct_share"), (20, "top20pct_share")):
        v = e["tail"][key] * 100
        ax.plot([pct], [v], "o", color=ORANGE)
        ax.annotate(f"top {pct}% of movies: {v:.0f}% of ratings", (pct, v), xytext=(pct + 8, v - 9 - pct * 0.3), fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7))
    ax.set_xlabel("share of movies, most rated first (%)")
    ax.set_ylabel("cumulative share of ratings (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    save(fig, "chart3_3_long_tail.png")

    # 3.4 ratings per user
    per_user = r.groupby("user_id").size()
    fig, ax = plt.subplots(figsize=(8, 3.0))
    bins = np.logspace(np.log10(1), np.log10(per_user.max() + 1), 40)
    ax.hist(per_user, bins=bins, color=BLUE)
    ax.set_xscale("log")
    ax.set_xlim(max(1, per_user.min() * 0.8), per_user.max() * 1.3)
    ax.axvline(per_user.median(), color=ORANGE, lw=1.5)
    ax.text(per_user.median() * 1.1, ax.get_ylim()[1] * 0.85, f"median {per_user.median():.0f}", color=ORANGE, fontsize=9)
    ax.set_xlabel("ratings per user up to March 2017 (log scale)")
    ax.set_ylabel("users")
    save(fig, "chart3_4_ratings_per_user.png")

    # 3.5 genres: volume and like rate
    gs = e["genres"]
    names = list(gs)[:18]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    yy = np.arange(len(names))
    a1.barh(yy, [gs[g][0] / 1000 for g in names], color=BLUE)
    a1.set_yticks(yy)
    a1.set_yticklabels(names, fontsize=8.5)
    a1.invert_yaxis()
    a1.set_xlabel("ratings (thousands)")
    a1.set_title("How much each genre is rated", fontsize=9.5, loc="left")
    likes = [gs[g][1] * 100 for g in names]
    a2.barh(yy, likes, color=[GREEN if v >= e["like_share"] * 100 else ORANGE for v in likes])
    a2.axvline(e["like_share"] * 100, color=GREY, ls="--", lw=1)
    a2.set_xlim(30, 70)
    a2.set_xlabel("share rated 4 stars or more (%)")
    a2.set_title("How often it is liked", fontsize=9.5, loc="left")
    save(fig, "chart3_5_genres.png")

    # 3.6 hour of day and day of week
    hs, hl, ds = e["hour_share"], e["hour_like"], e["dow_share"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.2), gridspec_kw={"width_ratios": [2.2, 1]})
    hrs = sorted(hs)
    a1.bar(hrs, [hs[h] * 100 for h in hrs], color=BLUE)
    a1.set_xlabel("hour of day (UTC)")
    a1.set_ylabel("share of ratings (%)")
    a1.set_xticks(range(0, 24, 3))
    a1b = a1.twinx()
    a1b.plot(hrs, [hl[h] * 100 for h in hrs], color=ORANGE, lw=1.8, marker="o", ms=3)
    a1b.set_ylabel("liked (%)", color=ORANGE)
    a1b.set_ylim(40, 60)
    a1b.spines["right"].set_visible(True)
    a2.bar(list(ds), [v * 100 for v in ds.values()], color=BLUE)
    a2.set_ylabel("share of ratings (%)")
    a2.tick_params(axis="x", labelsize=8)
    save(fig, "chart3_6_time_of_day.png")

    # 3.7 session length: sessions vs ratings
    sb = e["session_len_bins"]
    labs = list(sb["sessions"])
    s_tot, r_tot = sum(sb["sessions"].values()), sum(sb["ratings"].values())
    fig, ax = plt.subplots(figsize=(8, 3.2))
    xx = np.arange(len(labs))
    ax.bar(xx - 0.2, [sb["sessions"][k] / s_tot * 100 for k in labs], width=0.4, color=BLUE, label="share of sessions")
    ax.bar(xx + 0.2, [sb["ratings"][k] / r_tot * 100 for k in labs], width=0.4, color=ORANGE, label="share of ratings")
    ax.set_xticks(xx)
    ax.set_xticklabels(labs)
    ax.set_xlabel("ratings in the session (a new session starts after 30 minutes of silence)")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "chart3_7_session_length.png")

    # 3.8 movie age when rated
    ab = e["age_bands"]
    labs = list(ab)
    tot = sum(v[0] for v in ab.values())
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.bar(labs, [ab[k][0] / tot * 100 for k in labs], color=BLUE)
    for i, k in enumerate(labs):
        ax.text(i, ab[k][0] / tot * 100 + 0.8, f"liked {ab[k][1] * 100:.0f}%", ha="center", fontsize=8.5, color="#333333")
    ax.set_xlabel("age of the movie when it was rated (years since release)")
    ax.set_ylabel("share of ratings (%)")
    save(fig, "chart3_8_movie_age.png")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    r, movies, texts = load()
    e = analyse(r, movies, texts)
    OUT.write_text(json.dumps(e, indent=1))
    print("wrote reports/capstone/eda.json")
    charts(r, movies, e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
