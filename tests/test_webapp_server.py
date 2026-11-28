"""webapp/server.py (Module 10, checkpoint W1): the local web app server around the real request handler. Skipped when the artifacts are not built."""
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from .serving_real import OUT

ROOT = Path(__file__).resolve().parents[1]
HAVE = (OUT / "serving" / "users.npz").exists() and (OUT / "serving" / "bundle" / "items.npz").exists()
real = pytest.mark.skipif(not HAVE, reason="serving artifacts not built")


def load(name):
    spec = importlib.util.spec_from_file_location("webapp_" + name, ROOT / "webapp" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = load("server")


def test_titles_read_like_a_streaming_app():
    assert S.display_title("Rock, The (1996)") == ("The Rock", 1996)
    assert S.display_title("Beautiful Mind, A (2001)") == ("A Beautiful Mind", 2001)
    assert S.display_title("Déjà Vu (Deja Vu) (2006)") == ("Déjà Vu (Deja Vu)", 2006)
    assert S.display_title("No Year Here") == ("No Year Here", None)


def test_profiles_file_is_sane():
    data = json.loads((ROOT / "webapp" / "profiles.json").read_text())
    ps = data["profiles"]
    ids = [p["user_id"] for p in ps]
    assert len(ps) == 6 and len(set(ids)) == 6 and 63 in ids
    assert all("IMAX" not in p["top_genres"] and len(p["because_you_liked"]) > 0 for p in ps)
    assert len({p["top_genres"][0] for p in ps}) == 6  # six different leading tastes


@pytest.fixture(scope="module")
def srv():
    server, engine = S.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, engine
    server.shutdown()
    server.server_close()


def call(srv, path, body=None):
    url = f"http://127.0.0.1:{srv[0].server_address[1]}{path}"
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@real
def test_listens_on_this_machine_only(srv):
    assert srv[0].server_address[0] == "127.0.0.1"


@real
def test_home_has_four_rows_and_the_top_picks_are_the_handlers_list(srv):
    status, h = call(srv, "/api/home?user=63&record=0")
    assert status == 200
    rows = {r["id"]: r for r in h["rows"]}
    assert list(rows) == ["top_picks", "new_releases", "because_you_liked", "popular_now"]
    assert len(rows["top_picks"]["items"]) == 18 and all(r["items"] for r in h["rows"])
    # the same request straight to the handler gives the same 18 ranked titles
    eng = srv[1]
    s, ref = eng.H.handle(eng.app, "POST", "/recommend", {"user_id": 63, "gap_minutes": 10, "record_impressions": False})
    assert [x["movie_id"] for x in rows["top_picks"]["items"]] == [x["movie_id"] for x in ref["items"] if x["source"] == "ranker"][:18]
    assert any("SIMULATED" in label for label in h["labels"]) and "TMDB" in h["credit"]
    assert "baseline" in rows["popular_now"]["note"] and "SIMULATION, NOT AN A/B TEST" in rows["new_releases"]["note"]
    assert sum(1 for x in rows["new_releases"]["items"] if x["chosen_for_slot"]) == 2


@real
def test_rows_never_repeat_what_the_user_rated(srv):
    eng = srv[1]
    _, h = call(srv, "/api/home?user=140080&record=0")
    rec = eng.store.get_user(140080)
    seen = set(int(m) for m in eng.b.catalog[rec["seen"]])
    for row in h["rows"]:
        assert not seen & {x["movie_id"] for x in row["items"]}, row["id"]


@real
def test_explain_shows_the_37_clues_and_the_same_score(srv):
    _, h = call(srv, "/api/home?user=63&record=0")
    first = h["rows"][0]["items"][0]
    status, e = call(srv, f"/api/explain?user=63&movie={first['movie_id']}")
    assert status == 200 and len(e["clues"]) == 37 and e["rank_in_main_list"] == 1
    assert [c["name"] for c in e["clues"]] == srv[1].b.rankers["M2"].feature_names
    assert abs(e["score"] - first["score"]) < 1e-4 and e["hints"] and "not an exact breakdown" in e["note"]
    status, e3 = call(srv, f"/api/explain?user=63&movie={first['movie_id']}&model=M3b&device=mobile")
    assert status == 200 and len(e3["clues"]) == 41  # M3b: 37 + 4 SIMULATED device columns


@real
def test_bandit_learns_from_simulated_feedback(srv):
    call(srv, "/api/reset", {})
    _, h = call(srv, "/api/home?user=63&record=1")
    pick = next(x for x in h["rows"][1]["items"] if x["chosen_for_slot"])
    assert pick["impressions"] == 1
    status, fb = call(srv, "/api/feedback", {"user": 63, "movie": pick["movie_id"], "reward": 1})
    assert status == 200 and fb["impressions"] == 1 and fb["simulated_likes"] == 1 and "SIMULATED" in fb["labels"][0]
    _, h2 = call(srv, "/api/home?user=63&record=0")
    again = {x["movie_id"]: x for x in h2["rows"][1]["items"]}
    assert again[pick["movie_id"]]["simulated_likes"] == 1
    call(srv, "/api/reset", {})
    _, h3 = call(srv, "/api/home?user=63&record=0")
    assert all(x["impressions"] == 0 for x in h3["rows"][1]["items"])


@real
def test_context_controls_reach_the_engine(srv):
    _, near = call(srv, "/api/home?user=137379&gap=10&record=0")
    _, far = call(srv, "/api/home?user=137379&gap=4320&record=0")
    a, b = ({x["movie_id"] for x in r["rows"][0]["items"]} for r in (near, far))
    assert len(a - b) == 2  # the saved demo page: 2 of 18 titles change after a 3-day break
    _, m3b = call(srv, "/api/home?user=137379&model=M3b&device=mobile&record=0")
    assert m3b["device_simulated"] == "mobile" and any("Device is SIMULATED" in label for label in m3b["labels"])


@real
def test_errors_are_short_and_fixed(srv):
    assert call(srv, "/api/home?user=999999999") == (404, {"error": "unknown user"})
    assert call(srv, "/api/home?user=63&model=X") == (400, {"error": "model must be M2 or M3b"})
    assert call(srv, "/api/home?user=abc") == (400, {"error": "user must be a whole number"})
    assert call(srv, "/api/home?user=63&model=M3b&device=car")[0] == 400
    assert call(srv, "/api/feedback", {"user": 63})[0] == 400
    assert call(srv, "/static/../server.py") == (404, {"error": "not found"})
    assert call(srv, "/api/nothing") == (404, {"error": "not found"})


@real
def test_movie_details_come_from_the_local_tmdb_cache(srv):
    status, m = call(srv, "/api/movie?id=2571")  # The Matrix
    assert status == 200 and m["title"] == "The Matrix" and m["year"] == 1999 and m["overview"]


def fetch(srv, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{srv[0].server_address[1]}{path}") as r:
        return r.status, r.headers, r.read()


@real
def test_the_page_and_its_files_are_served_fresh(srv):
    status, headers, body = fetch(srv, "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html") and b"/static/app.js" in body and b"TMDB" in body
    for path, ctype in (("/static/app.js", "application/javascript"), ("/static/app.css", "text/css")):
        status, headers, body = fetch(srv, path)
        assert status == 200 and headers["Content-Type"] == ctype and headers["Cache-Control"] == "no-cache" and len(body) > 1000


@real
def test_the_page_builds_text_safely():
    js = (ROOT / "webapp" / "static" / "app.js").read_text()
    assert "innerHTML" not in js  # all text goes through textContent, so titles from the data can never become markup
    assert "fetch(path" in js and "http" not in js.split("async function api")[1].split("}")[0]  # only same-origin calls


@real
def test_search_finds_titles_in_a_sensible_order(srv):
    status, r = call(srv, "/api/search?q=toy%20story")
    assert status == 200 and [m["title"] for m in r["results"][:3]] == ["Toy Story", "Toy Story 2", "Toy Story 3"]
    status, r = call(srv, "/api/search?q=matrix")
    assert r["results"][0]["title"] == "The Matrix" and r["total"] >= 3
    assert call(srv, "/api/search?q=a")[0] == 400 and call(srv, "/api/search?q=" + "x" * 81)[0] == 400
    assert call(srv, "/api/search?q=zzqqxxnotamovie")[1]["results"] == []


def test_start_script_uses_the_server_with_open():
    sh = (ROOT / "webapp" / "start.sh").read_text()
    assert "webapp/server.py --open" in sh and "git rev-parse --git-common-dir" in sh
    S2 = load("server")
    assert S2.HOST == "127.0.0.1"


def test_enter_in_search_cannot_close_the_window_it_opens():
    js = (ROOT / "webapp" / "static" / "app.js").read_text()
    enter = js.split('e.key === "Enter" && searchHits.length')[1][:200]
    assert "e.preventDefault()" in enter  # found in the browser check: Enter used to press the Close button too
    assert '$("modal-close").focus();\n' not in js  # focus moves after the key event, never during it
