"""Download posters for the movies the web app can show (Module 10, checkpoint W3). YOU run it: it uses your TMDB key from .env.

    /home/sudu/ott-recsys/.venv/bin/python webapp/fetch_posters.py --dry-run     # counts only, no network
    /home/sudu/ott-recsys/.venv/bin/python webapp/fetch_posters.py               # a few minutes; safe to stop and rerun

Which movies: everything the six profiles can see in the app: their 230 candidates (top picks and new releases come from these), their
"Because you liked" rows, and the "Popular right now" rows at both clock settings. About 1,500 movies.

How: step 1 asks TMDB for each movie's poster path (one request per movie, at most 10 per second, cached in paths.json); step 2 downloads the
342-pixel-wide image from TMDB's image server, which needs no key. Resumable: a rerun skips what is already done.

Saves to data/processed/<run>/webapp_posters/ (git-ignored): <movieId>.jpg (or .png) and index.json (movie id -> file name).
Restart webapp/server.py afterwards to see the posters.

SECURITY: the key is read from .env inside Python and only ever placed in the request parameters. It is never printed, logged or written
to any file, and errors are reported by type only (their text can contain the full URL, key included).
This product uses the TMDB API but is not endorsed or certified by TMDB."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from ott_recsys.tmdb import BadKey, RateLimiter  # noqa: E402

API = "https://api.themoviedb.org/3/movie/"
IMAGES = "https://image.tmdb.org/t/p/w342"
SAFE_PATH = re.compile(r"^/[A-Za-z0-9_-]{6,64}\.(jpg|jpeg|png)$")  # what TMDB poster paths look like; anything else is ignored
MAX_BYTES = 3_000_000
EST_KB = 35


def env_file() -> Path | None:
    """.env of this folder, or of the main project when this is a git worktree (the file is only ever read by python-dotenv)."""
    if (ROOT / ".env").exists():
        return ROOT / ".env"
    try:
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None
    main = (ROOT / common).resolve().parent / ".env" if common else None
    return main if main and main.exists() else None


def load_key() -> str:
    path = env_file()
    if path is not None:
        from dotenv import load_dotenv
        load_dotenv(path)
    return os.environ.get("TMDB_API_KEY", "").strip()


def movies_to_fetch(engine) -> list:
    """Movie ids the app can show for its profiles (see the module docstring)."""
    ids = set()
    for uid in engine.profiles:
        engine.ensure_user(uid)
        rec = engine.store.get_user(uid)
        cand = [int(c) for c in rec["cand"] if c >= 0]
        ids.update(int(m) for m in engine.b.catalog[cand])
        for gap in (10.0, 4320.0):
            h = engine.home(uid, gap, "M2", "tv", record=False)
            for row in h["rows"]:
                ids.update(int(x["movie_id"]) for x in row["items"])
    return sorted(ids)


def poster_path(session, tmdb_id: int, key: str, limiter: RateLimiter, log, retries: int = 5, sleep=time.sleep):
    """TMDB's poster path for one movie: a string, '' (no poster or not found), or None (gave up)."""
    for attempt in range(retries):
        limiter.wait()
        try:
            r = session.get(f"{API}{int(tmdb_id)}", params={"api_key": key}, timeout=20)
        except Exception as exc:  # network or TLS error: the type only
            log(f"  lookup {tmdb_id}: {type(exc).__name__} (attempt {attempt + 1})")
            sleep(min(30, 2 ** attempt))
            continue
        if r.status_code == 200:
            p = (r.json() or {}).get("poster_path") or ""
            return p if SAFE_PATH.match(p) else ""
        if r.status_code == 404:
            return ""
        if r.status_code == 401:
            raise BadKey("TMDB rejected the API key (HTTP 401)")
        if r.status_code == 429:
            sleep(float(r.headers.get("Retry-After", 5)) + 1)
            continue
        log(f"  lookup {tmdb_id}: HTTP {r.status_code} (attempt {attempt + 1})")
        sleep(min(30, 2 ** attempt))
    return None


def download(session, path: str, target: Path, limiter: RateLimiter, retries: int = 4, sleep=time.sleep) -> bool:
    for attempt in range(retries):
        limiter.wait()
        try:
            r = session.get(IMAGES + path, timeout=30)
        except Exception:
            sleep(min(30, 2 ** attempt))
            continue
        ctype = r.headers.get("Content-Type", "")
        if r.status_code == 200 and ctype.startswith("image/") and 0 < len(r.content) <= MAX_BYTES:
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(target)  # atomic: a stopped run never leaves half a file
            return True
        if r.status_code == 404:
            return False
        sleep(min(30, 2 ** attempt))
    return False


def run(movie_ids, links: dict, out: Path, key: str, session, per_sec: float = 10.0, log=print, sleep=time.sleep) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    paths_file, index_file = out / "paths.json", out / "index.json"
    paths = json.loads(paths_file.read_text()) if paths_file.exists() else {}
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    stats = {"movies": len(movie_ids), "no_tmdb_id": 0, "looked_up": 0, "no_poster": 0, "downloaded": 0, "already_had": 0, "failed": 0, "stopped": None}
    limiter = RateLimiter(per_sec)

    def save():
        paths_file.write_text(json.dumps(paths))
        index_file.write_text(json.dumps(index))

    try:
        for k, mid in enumerate(movie_ids, 1):
            smid = str(int(mid))
            if smid in index and (out / index[smid]).exists():
                stats["already_had"] += 1
                continue
            tmdb_id = links.get(int(mid))
            if tmdb_id is None:
                stats["no_tmdb_id"] += 1
                continue
            if smid not in paths:
                p = poster_path(session, tmdb_id, key, limiter, log, sleep=sleep)
                if p is None:
                    stats["failed"] += 1
                    continue
                paths[smid] = p
                stats["looked_up"] += 1
            p = paths[smid]
            if not p:
                stats["no_poster"] += 1
                continue
            name = f"{int(mid)}{'.png' if p.endswith('.png') else '.jpg'}"
            if download(session, p, out / name, limiter, sleep=sleep):
                index[smid] = name
                stats["downloaded"] += 1
            else:
                stats["failed"] += 1
            if k % 100 == 0:
                save()
                log(f"  progress: {k}/{len(movie_ids)} movies ({stats['downloaded'] + stats['already_had']} posters so far)")
    except BadKey as problem:
        stats["stopped"] = str(problem)
    finally:
        save()
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="count the movies and estimate the size; no network")
    ap.add_argument("--limit", type=int, default=None, help="only the first N movies (a quick test)")
    args = ap.parse_args(argv)
    import server as S  # the web app's own engine: same profiles and rows as the page

    print("Loading the engine to list the movies the app can show...", flush=True)
    engine = S.Engine()
    movie_ids = movies_to_fetch(engine)[: args.limit]
    out = S.POSTER_DIR
    have = json.loads((out / "index.json").read_text()) if (out / "index.json").exists() else {}
    todo = [m for m in movie_ids if str(m) not in have]
    print(f"movies the app can show: {len(movie_ids)}; posters already saved: {len(movie_ids) - len(todo)}; to fetch: {len(todo)} "
          f"(about {len(todo) * EST_KB / 1024:.0f} MB, about {len(todo) * 2 / 10 / 60:.0f} to {len(todo) * 2 / 5 / 60:.0f} minutes)")
    print(f"saving to: {out.relative_to(S.ROOT) if out.is_relative_to(S.ROOT) else out}")
    if args.dry_run:
        print("DRY RUN: nothing downloaded.")
        return 0
    key = load_key()
    if not key:
        print("TMDB_API_KEY is missing from .env (looked in this folder and in the main project folder).")
        return 2
    import requests
    stats = run(movie_ids, engine._tmdb, out, key, requests.Session())
    print("finished: " + ", ".join(f"{k} {v}" for k, v in stats.items() if v is not None))
    if stats["stopped"]:
        print("STOPPED: " + stats["stopped"])
        return 2
    print("Restart webapp/server.py to see the posters. This product uses the TMDB API but is not endorsed or certified by TMDB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
