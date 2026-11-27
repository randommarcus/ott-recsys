"""Live demo: ask the recommender about ONE user and print the 20 titles, with every label the service attaches. Takes a few seconds.

  .venv/bin/python scripts/demo_live.py                    # the deployed Lambda in AWS (profile ott-dev; needs the redeploy steps first)
  .venv/bin/python scripts/demo_live.py --local            # the SAME request handler on this laptop: no AWS, no Zilliz, exact local search
  .venv/bin/python scripts/demo_live.py --compare          # the same user mid-session vs after a 3-day break; titles that differ are marked
  .venv/bin/python scripts/demo_live.py --model M3b --device mobile      # SIMULATED device, synthetic effect
  .venv/bin/python scripts/demo_live.py --mode live        # cloud only: live Zilliz vector search instead of the stored candidates
  .venv/bin/python scripts/demo_live.py --save build/demo_output.txt     # also write the text (keep it as a backup)

Requests never change the stored bandit counts (record_impressions is false) and use a fixed seed, so a rerun shows the same list.
The output holds no address, key or account number. Request clock, device and bandit feedback are SIMULATED and the labels say so."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_USER = 63  # a user whose list shows the two UCB new-release slots (user 137379 is the one on reports/module9_demo.html)
BREAK_MIN = 3 * 24 * 60
LINE = "-" * 78


class DemoError(Exception):
    """A problem with a fixed, safe reason (never text taken from an exception, which could hold an address or a key)."""

    def __init__(self, reason):
        super().__init__()
        self.reason = reason


class LocalClient:
    """The real request handler running in this process (same code as Lambda), with an in-memory store and exact numpy search."""

    def __init__(self, user_ids):
        import numpy as np
        from ott_recsys.config import Config
        from ott_recsys.serving import handler as H
        from ott_recsys.serving.bundle import Bundle
        from ott_recsys.serving.search import NumpySearch
        from ott_recsys.serving.store import MemoryStore
        from ott_recsys.serving_offline import record_at
        sv = Config(dataset_name="ml-25m", sample_users=20000, sample_seed=42).out_dir / "serving"
        a = dict(np.load(sv / "users.npz"))
        store = MemoryStore()
        for uid in user_ids:
            where = np.flatnonzero(a["user_id"] == uid)
            if not len(where):
                raise DemoError("user_id is not in the 20,000-user sample")
            store.put_user(record_at(a, int(where[0])))
        bundle = Bundle(sv / "bundle")
        self._H, self._app = H, H.App(bundle, store, store, searcher_factory=lambda: NumpySearch(bundle))

    def call(self, method, path, body=None):
        t0 = time.perf_counter()
        status, payload = self._H.handle(self._app, method, path, body or {})
        return status, payload, time.perf_counter() - t0


def ask(client, body):
    status, payload, secs = client.call("POST", "/recommend", {"seed": 1, "record_impressions": False, **body})
    if status != 200:
        raise DemoError(f"http-{status}")
    payload["_round_trip_ms"] = secs * 1000  # what the caller waited for, network and start-up included
    return payload


def render(resp, title, other_ids=None) -> list:
    """Plain-text lines for one reply. other_ids: movie ids of the other list; ranker titles not in it are marked."""
    out = [title, LINE, f"{'#':>2}  {'Title':<58}{'Source'}"]
    for x in resp["items"]:
        new = x["source"].startswith("bandit")
        src = f"NEW RELEASE (UCB), shown {x['arm_impressions_before']} times before" if new else "ranker"
        mark = "  <- not in the other list" if other_ids is not None and not new and x["position"] <= 18 and x["movie_id"] not in other_ids else ""
        out.append(f"{x['position']:>2}  {x['title'][:56]:<58}{src}{mark}")
    t, d = resp["timings_ms"], resp["diagnostics"]
    out += [LINE,
            f"Server time {t['server_total']:.1f} ms (user read {t['user_read']:.1f}, search {t['search']:.1f}, features {t['features']:.1f}, "
            f"ranker {t['ranker']:.1f}, bandit {t['bandit']:.1f})",
            f"Round trip from this machine: {resp.get('_round_trip_ms', float('nan')):.0f} ms (includes the network and, after a cold start, the start-up)",
            f"Cold start: {'yes' if d['cold_start'] else 'no'} | candidates in: {d['candidates_in']} | live fallback: {d['fallback'] or 'none'}",
            "Labels:"] + [f" - {label}" for label in resp["labels"]]
    return out


def ranker_ids(resp) -> set:
    """The top 18 titles chosen by the ranker (the same 18 that reports/module9_demo.html compares)."""
    ranked = [x for x in resp["items"] if not x["source"].startswith("bandit")][:18]
    return {x["movie_id"] for x in ranked}


def main(argv=None, client=None, out=print) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user-id", type=int, default=DEFAULT_USER)
    ap.add_argument("--local", action="store_true", help="run the handler on this laptop instead of calling AWS")
    ap.add_argument("--mode", choices=["precomputed", "live"], default="precomputed")
    ap.add_argument("--model", choices=["M2", "M3b"], default="M2")
    ap.add_argument("--device", choices=["tv", "mobile", "web", "tablet"], default="tv", help="only used with --model M3b (SIMULATED)")
    ap.add_argument("--gap-minutes", type=float, default=10.0, help="request time = the user's last activity + this gap (SIMULATED clock)")
    ap.add_argument("--compare", action="store_true", help="mid-session (10 min) against after a 3-day break")
    ap.add_argument("--save", help="also write the text to this file")
    ap.add_argument("--region", default="eu-central-1", choices=["eu-central-1", "ap-south-1"])
    ap.add_argument("--profile", default="ott-dev")
    args = ap.parse_args(argv)
    lines = []

    def emit(text=""):
        lines.append(text)
        out(text)

    try:
        if client is None:
            if args.local:
                client = LocalClient([args.user_id])
            else:
                import boto3
                from ott_recsys.serving_client import FunctionUrlClient
                client = FunctionUrlClient(boto3.Session(profile_name=args.profile, region_name=args.region), args.region)
        where = "this laptop (same handler code, no AWS)" if args.local else "the deployed AWS Lambda"
        status, health, _ = client.call("GET", "/health")
        if status == 200:
            emit(f"Service: {where} | ok | models {', '.join(health['models'])} | {health['items']} movies | live search configured: "
                 f"{'yes' if health['live_configured'] else 'no'}")
        body = {"user_id": args.user_id, "mode": args.mode, "model": args.model}
        if args.model == "M3b":
            body["device"] = args.device
        if args.compare:
            near = ask(client, {**body, "gap_minutes": 10})
            far = ask(client, {**body, "gap_minutes": BREAK_MIN})
            emit()
            for line in render(near, f"User {args.user_id}: 10 minutes after their last activity (mid-session)", ranker_ids(far)):
                emit(line)
            emit()
            for line in render(far, f"User {args.user_id}: after a 3-day break (new session)", ranker_ids(near)):
                emit(line)
            emit()
            emit(f"{len(ranker_ids(near) - ranker_ids(far))} of {len(ranker_ids(near))} ranked titles differ.")
        else:
            resp = ask(client, {**body, "gap_minutes": args.gap_minutes})
            emit()
            for line in render(resp, f"User {args.user_id} | model {args.model} | mode {args.mode} | {args.gap_minutes:g} min after their last activity"):
                emit(line)
        if args.save:
            path = Path(args.save)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out(f"\nSaved: {path}")
        return 0
    except DemoError as problem:
        out("Request failed: " + problem.reason)
        return 1
    except Exception as exc:  # only the type: a message could contain an address or a key
        out(f"Request failed: {type(exc).__name__}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
