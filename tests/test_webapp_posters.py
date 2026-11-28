"""webapp/fetch_posters.py (Module 10, checkpoint W3) against a fake TMDB: no network, no real key."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
spec = importlib.util.spec_from_file_location("webapp_fetch_posters", ROOT / "webapp" / "fetch_posters.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

KEY = "CANARY-KEY-5f1e9a"


class Resp:
    def __init__(self, status, payload=None, content=b"", ctype="application/json"):
        self.status_code, self._payload, self.content, self.headers = status, payload, content, {"Content-Type": ctype}

    def json(self):
        return self._payload


class FakeTMDB:
    """Movie 1 has a poster, movie 2 has none, movie 3 is unknown to TMDB, movie 4 has an odd path, movie 5 makes the image server fail."""

    def __init__(self, bad_key=False):
        self.calls, self.bad_key = [], bad_key

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        if url.startswith(P.API):
            assert params == {"api_key": KEY}  # the key travels only in the parameters
            if self.bad_key:
                return Resp(401)
            tid = int(url.rsplit("/", 1)[1])
            return {101: Resp(200, {"poster_path": "/abcdEF12gh.jpg"}), 102: Resp(200, {"poster_path": None}), 103: Resp(404),
                    104: Resp(200, {"poster_path": "/../../etc/passwd"}), 105: Resp(200, {"poster_path": "/zzzzzzzz9.jpg"})}[tid]
        if url.endswith("/abcdEF12gh.jpg"):
            return Resp(200, content=b"\xff\xd8fakejpeg", ctype="image/jpeg")
        return Resp(500, content=b"oops", ctype="text/plain")


LINKS = {1: 101, 2: 102, 3: 103, 4: 104, 5: 105, 6: None}


def go(tmp_path, tmdb, log):
    return P.run([1, 2, 3, 4, 5, 6], LINKS, tmp_path, KEY, tmdb, per_sec=1000, log=log, sleep=lambda s: None)


def test_downloads_what_exists_and_records_the_rest(tmp_path):
    lines = []
    stats = go(tmp_path, FakeTMDB(), lines.append)
    assert stats["downloaded"] == 1 and stats["no_poster"] == 3 and stats["no_tmdb_id"] == 1 and stats["failed"] == 1
    assert json.loads((tmp_path / "index.json").read_text()) == {"1": "1.jpg"} and (tmp_path / "1.jpg").read_bytes().startswith(b"\xff\xd8")
    assert json.loads((tmp_path / "paths.json").read_text())["4"] == ""  # an odd path is never fetched or used as a file name


def test_the_key_never_reaches_the_output_or_any_file(tmp_path):
    lines = []
    go(tmp_path, FakeTMDB(), lines.append)
    assert KEY not in "\n".join(lines)
    for f in tmp_path.iterdir():
        assert KEY.encode() not in f.read_bytes(), f.name


def test_a_rerun_skips_finished_work(tmp_path):
    go(tmp_path, FakeTMDB(), print)
    again = FakeTMDB()
    stats = go(tmp_path, again, print)
    assert stats["already_had"] == 1
    assert not any(u.endswith("101") for u in again.calls)  # movie 1 is not looked up or downloaded again
    assert not any(u.startswith(P.API) and u.rsplit("/", 1)[1] in ("102", "103", "104") for u in again.calls)  # known "no poster" is cached


def test_a_rejected_key_stops_at_once(tmp_path):
    tmdb = FakeTMDB(bad_key=True)
    stats = go(tmp_path, tmdb, print)
    assert stats["stopped"] and "401" in stats["stopped"] and len(tmdb.calls) == 1


@pytest.mark.parametrize("path, ok", [("/abcdEF12gh.jpg", True), ("/x.jpg", False), ("/a/../b.jpg", False), ("https://evil/x.jpg", False), ("/abcdefgh.gif", False)])
def test_only_normal_poster_paths_are_accepted(path, ok):
    assert bool(P.SAFE_PATH.match(path)) is ok
