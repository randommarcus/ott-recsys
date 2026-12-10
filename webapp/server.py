"""Local web app server: the streaming-style front end talks to the REAL request handler running on this laptop (Module 10, Option B).

    /home/sudu/ott-recsys/.venv/bin/python webapp/server.py            # then open http://127.0.0.1:8000
    /home/sudu/ott-recsys/.venv/bin/python webapp/server.py --port 8080

What runs here is the same code that ran in AWS Lambda (ott_recsys.serving.handler), with the same bundle and the same 20,000 user records, but an
in-memory store instead of DynamoDB and exact numpy search instead of Zilliz. No cloud, no keys, no cost. The server listens on 127.0.0.1 only,
so other machines on the network cannot reach it. Standard library only (http.server); nothing to install.

API (JSON):
  GET  /api/health
  GET  /api/profiles                                     the "Who's watching?" profiles (webapp/profiles.json)
  GET  /api/home?user=63&gap=10&model=M2&device=tv&record=1
         rows: top_picks (the ranker, positions 1-18), new_releases (UCB, SIMULATED feedback), because_you_liked (item-kNN on past likes),
         popular_now (the popularity BASELINE, for contrast). record=1 counts the new-release impressions (in memory only).
  GET  /api/explain?user=63&movie=1234&gap=10&model=M2  the clues the ranker saw for one movie in this request, with plain-language hints
  GET  /api/movie?id=1234                                details for one movie (title, year, genres, overview from the TMDB cache)
  GET  /api/search?q=matrix                              title search over the whole catalog (starts-with first, then by number of likes)
  POST /api/feedback  {"user": 63, "movie": 1234, "reward": 1}   a SIMULATED like (1) or dislike (0) for a new release
  POST /api/reset                                        clears the in-memory bandit counts
Request clock, device and bandit feedback are SIMULATED; every response says so. Errors carry a fixed message or an exception type only."""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from ott_recsys.config import Config  # noqa: E402

CFG = Config(dataset_name="ml-25m", sample_users=20000, sample_seed=42)
HOST = os.environ.get("OTT_WEBAPP_HOST", "127.0.0.1")  # 0.0.0.0 only inside the Docker container, published to the host's 127.0.0.1
STATIC = HERE / "static"
POSTER_DIR = Path(os.environ.get("OTT_WEBAPP_POSTERS", str(CFG.out_dir / "webapp_posters")))  # filled by fetch_posters.py (git-ignored); override for tests
TMDB_CACHE = ROOT / "data" / "raw" / "tmdb"
ROW_LEN = 12
SHELF_S = 365 * 86400
TMDB_CREDIT = "This product uses the TMDB API but is not endorsed or certified by TMDB."


class ApiError(Exception):
    """A request problem with a fixed, safe message."""

    def __init__(self, status: int, message: str):
        super().__init__()
        self.status, self.message = status, message


def display_title(ml_title: str):
    """MovieLens 'Rock, The (1996)' -> ('The Rock', 1996)."""
    m = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", ml_title)
    title, year = (m.group(1), int(m.group(2))) if m else (ml_title, None)
    m2 = re.match(r"^(.*), (The|A|An|Les|La|Le|Il|Das|Der|Die|El)$", title)
    if m2:
        title = f"{m2.group(2)} {m2.group(1)}"
    return title, year


def percentile_rank(values: np.ndarray, x: float) -> float:
    """Share of the finite values that are below x (0 to 1); NaN when x is NaN."""
    v = values[np.isfinite(values)]
    if not np.isfinite(x) or not len(v):
        return float("nan")
    return float((v < x).mean())


class Engine:
    """The real handler plus the data the page needs. One lock: the in-memory store is not meant for parallel writes."""

    def __init__(self):
        import pandas as pd
        from ott_recsys.serving import handler as H
        from ott_recsys.serving.bundle import Bundle
        from ott_recsys.serving.search import NumpySearch
        from ott_recsys.serving.store import MemoryStore
        from ott_recsys.serving_offline import record_at

        sv = CFG.out_dir / "serving"
        self.H, self._record_at = H, record_at
        self.b = b = Bundle(sv / "bundle")
        self.users = dict(np.load(sv / "users.npz"))
        self._row_of = {int(u): i for i, u in enumerate(self.users["user_id"])}
        self.store = MemoryStore()
        self.app = H.App(b, self.store, self.store, searcher_factory=lambda: NumpySearch(b))
        self.lock = threading.Lock()
        movies = pd.read_parquet(CFG.out_dir / "movies.parquet")
        links = pd.read_parquet(CFG.out_dir / "links.parquet")
        self._ml = {int(r.movieId): (r.title, r.genres) for r in movies.itertuples()}
        self._tmdb = {int(r.movieId): (None if pd.isna(r.tmdbId) else int(r.tmdbId)) for r in links.itertuples()}
        self._details = {}
        data = json.loads((HERE / "profiles.json").read_text())
        self.profiles = {p["user_id"]: p for p in data["profiles"]}
        self._pop_cache = {}
        # search: display titles, plus how many likes each movie has in the whole history (for ordering the matches)
        likes = np.diff(b.pop_start)
        self._search = []
        for mid, (ml_title, _) in self._ml.items():
            c = int(b.cat_index([mid])[0])
            if c >= 0:
                title, year = display_title(ml_title)
                self._search.append((mid, title.lower(), int(likes[c])))
        posters = POSTER_DIR / "index.json"
        self.posters = {int(k): v for k, v in json.loads(posters.read_text()).items()} if posters.exists() else {}

    # ------------------------------------------------------------------ helpers
    def ensure_user(self, uid: int) -> None:
        if uid not in self.store._users:
            if uid not in self._row_of:
                raise ApiError(404, "unknown user")
            self.store.put_user(self._record_at(self.users, self._row_of[uid]))

    def movie(self, movie_id: int) -> dict:
        if movie_id in self._details:
            return self._details[movie_id]
        if movie_id not in self._ml:
            raise ApiError(404, "unknown movie")
        ml_title, genres = self._ml[movie_id]
        title, year = display_title(ml_title)
        d = {"movie_id": movie_id, "title": title, "year": year, "genres": [g for g in str(genres).split("|") if g and g != "(no genres listed)"],
             "overview": None, "tagline": None, "runtime": None,
             "poster": f"/posters/{self.posters[movie_id]}" if movie_id in self.posters else None}
        tmdb_id = self._tmdb.get(movie_id)
        if tmdb_id is not None and (TMDB_CACHE / f"{tmdb_id}.json").exists():
            try:
                t = json.loads((TMDB_CACHE / f"{tmdb_id}.json").read_text())
                d.update({"overview": t.get("overview") or None, "tagline": t.get("tagline") or None, "runtime": t.get("runtime") or None})
            except ValueError:
                pass
        self._details[movie_id] = d
        return d

    def _cat(self, movie_id: int) -> int:
        c = int(self.b.cat_index([movie_id])[0])
        if c < 0:
            raise ApiError(404, "unknown movie")
        return c

    def _pop_asof(self, t_req: int) -> np.ndarray:
        """Likes per movie strictly before t_req (all users), cached per day."""
        day = int(t_req) // 86400
        if day not in self._pop_cache:
            b = self.b
            self._pop_cache[day] = np.array([np.searchsorted(b.pop_ts[b.pop_start[i]:b.pop_start[i + 1]], day * 86400, side="left")
                                             for i in range(len(b.catalog))], dtype=np.float64)
        return self._pop_cache[day]

    @staticmethod
    def _body(user, gap, model, device):
        if model not in ("M2", "M3b"):
            raise ApiError(400, "model must be M2 or M3b")
        body = {"user_id": user, "gap_minutes": gap, "model": model}
        if model == "M3b":
            body["device"] = device
        return body

    # ------------------------------------------------------------------ endpoints
    def home(self, user: int, gap: float, model: str, device: str, record: bool) -> dict:
        t0 = time.perf_counter()
        with self.lock:
            self.ensure_user(user)
            status, resp = self.H.handle(self.app, "POST", "/recommend", {**self._body(user, gap, model, device), "record_impressions": record})
            if status != 200:
                raise ApiError(status, resp.get("error", "request failed"))
            b, rec = self.b, self.store.get_user(user)
            seen = set(int(x) for x in (rec["seen"] if rec.get("seen") is not None else []))
            t_req = int(resp["clock"]["request_ts"])

            def card(movie_id, **extra):
                return {**self.movie(int(movie_id)), **extra}

            top = [card(x["movie_id"], position=x["position"], score=x["score"]) for x in resp["items"] if x["source"] == "ranker"][:18]

            # new releases: the two UCB picks first, then the other eligible new releases in UCB order (same rule and counts the handler uses)
            from ott_recsys.serving.ucb import C_PREREGISTERED, ucb_keys
            cand = np.asarray(rec["cand"], dtype=np.int64)
            lane = cand[200:][cand[200:] >= 0]
            rel = b.rel_ts[lane]
            eligible = lane[np.isfinite(rel) & (rel <= t_req) & (rel > t_req - SHELF_S)]
            picks = [x for x in resp["items"] if x["source"].startswith("bandit")]
            pick_ids = {int(x["movie_id"]) for x in picks}
            new_rows = [card(x["movie_id"], chosen_for_slot=x["position"], impressions=x["arm_impressions_before"] + (1 if record else 0),
                             simulated_likes=x["arm_simulated_likes_before"]) for x in picks]
            if len(eligible):
                n, s = self.store.get_arms(eligible)
                keys = ucb_keys(n, s, C_PREREGISTERED, np.random.default_rng(0))
                for j in np.argsort(-keys, kind="stable"):
                    mid = int(b.catalog[eligible[j]])
                    if mid not in pick_ids and len(new_rows) < ROW_LEN:
                        new_rows.append(card(mid, chosen_for_slot=None, impressions=int(n[j]), simulated_likes=int(s[j])))

            # because you liked: people who liked the profile's most recent like also liked (item-kNN, precomputed in profiles.json)
            because, anchor = [], None
            prof = self.profiles.get(user)
            if prof and prof.get("because_you_liked"):
                anchor = int(prof["because_anchor"])
                because = [card(m) for m in prof["because_you_liked"] if self._cat(m) not in seen][:ROW_LEN]

            # popular now: the popularity BASELINE as of the request time, excluding what the user already rated
            pop = self._pop_asof(t_req)
            popular = []
            for c in np.argsort(-pop, kind="stable"):
                if c not in seen and np.isfinite(b.rel_ts[c]) and b.rel_ts[c] <= t_req:
                    popular.append(card(int(b.catalog[c]), likes_before=int(pop[c])))
                if len(popular) >= ROW_LEN:
                    break

        rows = [{"id": "top_picks", "title": "Top picks for you", "kind": "ranker", "items": top},
                {"id": "new_releases", "title": "New releases for you", "kind": "bandit", "items": new_rows,
                 "note": "Picked by the UCB bandit (c = 0.2). Likes are SIMULATED: SIMULATION, NOT AN A/B TEST."},
                {"id": "because_you_liked", "title": f"Because you liked {self.movie(anchor)['title']}" if anchor else "Because you liked", "kind": "content",
                 "items": because, "note": "People who liked it also liked these (item-kNN on past likes), not ranked by the model."},
                {"id": "popular_now", "title": "Popular right now", "kind": "baseline", "items": popular,
                 "note": "The simple popularity baseline, for comparison: the same list for everyone, minus what you have rated."}]
        return {"user": user, "profile": prof, "model": model, "device_simulated": resp["device_simulated"], "clock": resp["clock"],
                "labels": resp["labels"], "rows": rows, "engine_timings_ms": resp["timings_ms"], "diagnostics": resp["diagnostics"],
                "page_ms": round((time.perf_counter() - t0) * 1000, 1), "credit": TMDB_CREDIT}

    def explain(self, user: int, movie_id: int, gap: float, model: str, device: str) -> dict:
        from ott_recsys.serving.features import build_request_features, matrix
        with self.lock:
            self.ensure_user(user)
            self._body(user, gap, model, device)  # validates model
            if model == "M3b" and device not in ("tv", "mobile", "web", "tablet"):
                raise ApiError(400, "M3b needs a SIMULATED device: tv, mobile, web or tablet")
            b, rec = self.b, self.store.get_user(user)
            t_req = int(rec["last_ts"]) + max(1, int(round(gap * 60)))
            f = build_request_features(b, rec, rec["cand"], t_req, device=device if model == "M3b" else None)
            ranker = b.rankers[model]
            X = matrix(f, ranker.feature_names)
            score = ranker.predict(X)
        c = self._cat(movie_id)
        rows = np.flatnonzero(f["_cand"] == c)
        if not len(rows):
            raise ApiError(404, "this movie is not among the user's 230 candidates at this time")
        r = int(rows[0])
        main = ~f["_lane"]
        rank = int((score[main] > score[r]).sum()) + 1 if main[r] else None
        col = {n: X[:, i] for i, n in enumerate(ranker.feature_names)}
        clues = [{"name": n, "value": None if not np.isfinite(col[n][r]) else round(float(col[n][r]), 4)} for n in ranker.feature_names]

        def high(name, q=0.75):
            p = percentile_rank(col[name].astype(float), float(col[name][r]))
            return np.isfinite(p) and p >= q

        hints = []
        if np.isfinite(col["tt_rank"][r]):
            hints.append(f"#{int(col['tt_rank'][r]) + 1} of 200 in your two-tower shortlist")
        if high("ncf_logit"):
            hints.append("The NCF model expects you to like it")
        if high("genre_aff"):
            hints.append("Strong match with your favourite genres")
        if high("content_sim"):
            hints.append("Its story is similar to films you liked")
        if high("pop_asof"):
            hints.append("Popular with other viewers at this time")
        if col["lane"][r] == 1:
            hints.append("New release: nobody had liked it in the training data")
        if np.isfinite(col["item_age_days"][r]) and col["item_age_days"][r] < 365:
            hints.append("Released within the last year")
        if col["in_session"][r] == 1 and high("sess_genre_match"):
            hints.append("Fits what you have been watching in this session")
        return {"user": user, "movie": self.movie(movie_id), "model": model, "score": round(float(score[r]), 5), "rank_in_main_list": rank,
                "candidates": int(len(f["_cand"])), "hints": hints, "clues": clues,
                "note": "These are the clues the ranker saw for this movie. Its score comes from 351 trees combining all of them, "
                        "so the hints describe the clues; they are not an exact breakdown of the score."}

    def search(self, q: str, limit: int = 12) -> dict:
        q = " ".join(q.lower().split())
        if len(q) < 2:
            raise ApiError(400, "type at least 2 characters")
        if len(q) > 80:
            raise ApiError(400, "search text is too long")
        hits = []
        for mid, title, likes in self._search:
            if q in title:
                rank = 0 if title.startswith(q) else 1 if f" {q}" in f" {title}" else 2
                hits.append((rank, -likes, title, mid))
        hits.sort()
        return {"query": q, "results": [self.movie(mid) for _, _, _, mid in hits[:limit]], "total": len(hits)}

    def feedback(self, user: int, movie_id: int, reward: int) -> dict:
        with self.lock:
            c = self._cat(movie_id)
            status, resp = self.H.handle(self.app, "POST", "/feedback", {"arm_id": c, "reward": reward})
            if status != 200:
                raise ApiError(status, resp.get("error", "request failed"))
            n, s = self.store.get_arms([c])
        return {"ok": True, "movie_id": movie_id, "impressions": int(n[0]), "simulated_likes": int(s[0]), "labels": resp["labels"]}

    def reset(self) -> dict:
        with self.lock:
            self.store._arms.clear()
        return {"ok": True}


# ---------------------------------------------------------------------------- HTTP layer
def _int(q, name, default=None):
    v = q.get(name, [None])[0]
    if v is None:
        if default is None:
            raise ApiError(400, f"{name} is required")
        return default
    try:
        return int(v)
    except ValueError:
        raise ApiError(400, f"{name} must be a whole number") from None


def _float(q, name, default):
    v = q.get(name, [None])[0]
    try:
        return default if v is None else float(v)
    except ValueError:
        raise ApiError(400, f"{name} must be a number") from None


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ott-webapp"

        def log_message(self, fmt, *args):  # quiet: the console shows only our own short lines
            pass

        def _send(self, status, payload=None, raw=None, ctype="application/json"):
            body = raw if raw is not None else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            # page files are re-checked on every load (so an update shows at once); only poster images may be cached
            self.send_header("Cache-Control", "max-age=86400" if ctype.startswith("image/") else "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, base: Path, rel: str):
            target = (base / rel).resolve()
            if base.resolve() not in target.parents or not target.is_file():  # no ../ escapes
                raise ApiError(404, "not found")
            types = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "application/javascript", ".jpg": "image/jpeg",
                     ".png": "image/png", ".svg": "image/svg+xml", ".webp": "image/webp"}
            self._send(200, raw=target.read_bytes(), ctype=types.get(target.suffix, "application/octet-stream"))

        def _route(self, method):
            url = urlsplit(self.path)
            q = parse_qs(url.query)
            p = url.path
            if method == "GET":
                if p == "/api/health":
                    return {"ok": True, "engine": "local (same handler as AWS Lambda)", "models": sorted(engine.b.rankers),
                            "movies": int(len(engine.b.catalog)), "profiles": len(engine.profiles), "posters": len(engine.posters)}
                if p == "/api/profiles":
                    return {"profiles": list(engine.profiles.values()), "credit": TMDB_CREDIT}
                if p == "/api/home":
                    return engine.home(_int(q, "user"), _float(q, "gap", 10.0), q.get("model", ["M2"])[0], q.get("device", ["tv"])[0],
                                       _int(q, "record", 1) == 1)
                if p == "/api/explain":
                    return engine.explain(_int(q, "user"), _int(q, "movie"), _float(q, "gap", 10.0), q.get("model", ["M2"])[0], q.get("device", ["tv"])[0])
                if p == "/api/search":
                    return engine.search(q.get("q", [""])[0])
                if p == "/api/movie":
                    return engine.movie(_int(q, "id"))
                if p in ("/", "/index.html"):
                    return self._file(STATIC, "index.html")
                if p.startswith("/static/"):
                    return self._file(STATIC, p[len("/static/"):])
                if p.startswith("/posters/"):
                    return self._file(POSTER_DIR, p[len("/posters/"):])
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}") if length else {}
                except ValueError:
                    raise ApiError(400, "body must be JSON") from None
                if not isinstance(body, dict):
                    raise ApiError(400, "body must be a JSON object")
                if p == "/api/feedback":
                    try:
                        user, movie, reward = int(body["user"]), int(body["movie"]), int(body["reward"])
                    except (KeyError, TypeError, ValueError):
                        raise ApiError(400, "user, movie and reward (0 or 1) are required") from None
                    return engine.feedback(user, movie, reward)
                if p == "/api/reset":
                    return engine.reset()
            raise ApiError(404, "not found")

        def _handle(self, method):
            try:
                out = self._route(method)
                if out is not None:
                    self._send(200, out)
            except ApiError as problem:
                self._send(problem.status, {"error": problem.message})
            except Exception as exc:  # the type only: never message text
                self._send(500, {"error": "internal error", "type": type(exc).__name__})

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return Handler


def make_server(port: int = 8000, engine: Engine | None = None):
    engine = engine or Engine()
    server = ThreadingHTTPServer((HOST, port), make_handler(engine))
    server.daemon_threads = True
    return server, engine


def open_browser(url: str) -> None:
    """Open the page in the default browser. Under WSL, the Windows browser (it can reach 127.0.0.1 in WSL)."""
    import subprocess
    import webbrowser
    try:
        if "microsoft" in Path("/proc/version").read_text().lower():
            subprocess.run(["explorer.exe", url], check=False, timeout=10)
            return
    except OSError:
        pass
    webbrowser.open(url)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the page in the browser once the server is ready")
    args = ap.parse_args(argv)
    print("Loading the engine (bundle, 20,000 user records, movie details)...", flush=True)
    server, engine = make_server(args.port)
    print(f"Ready: open http://{HOST}:{server.server_address[1]} in your browser. "
          f"{len(engine.profiles)} profiles, {len(engine.posters)} posters. Press Ctrl+C to stop.", flush=True)
    if args.open:
        threading.Timer(0.5, open_browser, args=(f"http://{HOST}:{server.server_address[1]}",)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
