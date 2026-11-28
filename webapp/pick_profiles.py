"""Choose the "Who's watching?" profiles for the web app and write webapp/profiles.json. LOCAL ONLY: contacts nothing.

    /home/sudu/ott-recsys/.venv/bin/python webapp/pick_profiles.py

A profile is a real MovieLens user from the 20,000-user sample, labelled by the genres they like noticeably more than average. Rules:
  * the user has a two-tower vector and a content profile (so every row of the home screen can be filled) and at least 40 likes
    (user 63, the demo_live.py user, needs only 10);
  * their list at the default clock (10 minutes after their last activity) has the two UCB new-release slots, so the bandit row shows;
  * the six profiles lean towards six different genres (IMAX is a screen format, so it is never a label).
Likes come from the TRAIN and VALIDATION periods only; the test portion is never read."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ott_recsys.config import Config  # noqa: E402
from ott_recsys.data import load_user_split  # noqa: E402

CFG = Config(dataset_name="ml-25m", sample_users=20000, sample_seed=42)
OUT = Path(__file__).resolve().parent / "profiles.json"
FIRST = 63  # the user from scripts/demo_live.py (romantic comedies, two new-release slots)
TARGETS = ["Action", "Animation", "Horror", "Sci-Fi", "Documentary", "Crime", "Musical", "War"]
NOT_TASTES = ["IMAX"]
N_PROFILES = 6


def main() -> int:
    from ott_recsys.serving import handler as H
    from ott_recsys.serving.bundle import Bundle
    from ott_recsys.serving.search import NumpySearch
    from ott_recsys.serving.store import MemoryStore
    from ott_recsys.serving_offline import record_at

    sv = CFG.out_dir / "serving"
    b = Bundle(sv / "bundle")
    a = dict(np.load(sv / "users.npz"))
    split = load_user_split(CFG)  # train and validation only; split.test is never touched
    hist = __import__("pandas").concat([split.train, split.val])
    likes = hist[hist["label"] == 1].sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")

    G = b.genre_m  # [items, 19] genre flags in catalog order
    base = G[b.cat_index(likes["item_id"].to_numpy())].mean(0)  # how common each genre is among all likes
    by_user = {u: g["item_id"].to_numpy() for u, g in likes.groupby("user_id")}

    ok = a["has_ttvec"] & a["has_prof"]
    pool = [int(u) for u in a["user_id"][ok] if len(by_user.get(int(u), ())) >= 40]
    first_ok = bool(ok[list(a["user_id"]).index(FIRST)]) and len(by_user.get(FIRST, ())) >= 10
    store = MemoryStore()
    index = {int(u): i for i, u in enumerate(a["user_id"])}

    def lift(u):
        g = G[b.cat_index(by_user[u])].mean(0)
        return g / np.maximum(base, 1e-9)

    def has_two_new_releases(u):
        if u not in store._users:
            store.put_user(record_at(a, index[u]))
        app = H.App(b, store, store, searcher_factory=lambda: NumpySearch(b))
        s, r = H.handle(app, "POST", "/recommend", {"user_id": u, "seed": 1, "record_impressions": False, "gap_minutes": 10})
        return s == 200 and sum(x["source"].startswith("bandit") for x in r["items"]) == 2

    def label(u):
        lf = lift(u).copy()
        lf[[b.genre_names.index(g) for g in NOT_TASTES]] = -1  # a screen format, not a taste
        return [b.genre_names[i] for i in np.argsort(-lf)[:2]]

    chosen = [FIRST] if first_ok and has_two_new_releases(FIRST) else []
    used = set(label(chosen[0])) if chosen else set()
    rng = np.random.default_rng(0)
    sample = [int(x) for x in rng.choice(pool, size=min(1500, len(pool)), replace=False)]
    lifts = {u: lift(u) for u in sample}
    for genre in TARGETS:
        if len(chosen) >= N_PROFILES:
            break
        if genre in used:
            continue
        gi = b.genre_names.index(genre)
        for u in sorted(sample, key=lambda u: -lifts[u][gi]):
            if u in chosen or lifts[u][gi] < 1.5 or label(u)[0] != genre or label(u)[1] in used:
                continue
            if has_two_new_releases(u):
                chosen.append(u)
                used.update(label(u))
                break

    # "Because you liked X": people who liked X also liked (item-kNN cosine on train + validation likes), minus what the user rated
    pop = likes["item_id"].value_counts()
    likers = likes.groupby("item_id")["user_id"].apply(np.array)

    def also_liked(anchor, seen, k=12):
        ua = likers.get(anchor, np.array([], dtype=np.int64))
        co = likes[likes["user_id"].isin(ua)]["item_id"].value_counts().drop(anchor, errors="ignore")
        co = co[(co >= 3) & ~co.index.isin(seen)]
        sim = (co / np.sqrt(len(ua) * pop[co.index])).sort_values(ascending=False, kind="mergesort")
        return [int(m) for m in sim.index[:k]]

    profiles = []
    for u in chosen:
        top = label(u)
        rec = record_at(a, index[u])
        seen = set(int(m) for m in b.catalog[rec["seen"]])
        recent = [int(m) for m in by_user[u][-8:][::-1]]  # newest first
        profiles.append({"user_id": u, "label": f"{top[0]} and {top[1]}", "top_genres": top, "n_likes": int(len(by_user[u])),
                         "recent_likes": recent, "because_anchor": recent[0], "because_you_liked": also_liked(recent[0], seen)})
    OUT.write_text(json.dumps({"note": "Real MovieLens users from the 20,000-user sample (train and validation likes only). "
                                       "Labels are the two genres each user likes most above average. because_you_liked: people who liked the "
                                       "anchor also liked (item-kNN cosine, at least 3 shared likers), excluding what the user rated.",
                               "profiles": profiles}, indent=1))
    for p in profiles:
        print(f"  user {p['user_id']:>6}  {p['label']:<28} likes {p['n_likes']}")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(profiles)} profiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
