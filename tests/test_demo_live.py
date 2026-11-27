"""scripts/demo_live.py: the one-request demo printout (no AWS needed: a fake client, and the real handler on this laptop when the artifacts exist)."""
import pytest

from ott_recsys.serving import LABEL_BANDIT, LABEL_CLOCK

from .aws_fakes import load_script
from .serving_real import OUT

demo = load_script("demo_live")
HAVE = (OUT / "serving" / "users.npz").exists() and (OUT / "serving" / "bundle" / "items.npz").exists()
real = pytest.mark.skipif(not HAVE, reason="serving artifacts not built")

CANARY = "https://CANARY-HOST-9d2f.invalid/secret-token"


def reply(shift=0):
    items = [{"position": i, "movie_id": 100 + i + shift, "title": f"Movie {i + shift}", "source": "ranker", "new_release_lane": False, "score": 1.0} for i in range(1, 19)]
    items += [{"position": 19 + j, "movie_id": 900 + j, "title": f"New film {j}", "source": "bandit UCB c=0.2", "new_release_lane": True, "score": 0.5,
               "arm_impressions_before": 3, "arm_simulated_likes_before": 1} for j in range(2)]
    return {"user_id": 1, "items": items, "labels": [LABEL_CLOCK, LABEL_BANDIT + ": arm counts include SIMULATED feedback"],
            "timings_ms": {"user_read": 3.0, "search": 0.0, "features": 2.0, "ranker": 70.0, "bandit": 0.1, "server_total": 80.0},
            "diagnostics": {"cold_start": False, "candidates_in": 230, "fallback": None}}


class FakeClient:
    def __init__(self, shift_by_gap=False):
        self.calls, self.shift_by_gap = [], shift_by_gap

    def call(self, method, path, body=None):
        self.calls.append((method, path, dict(body or {})))
        if path == "/health":
            return 200, {"ok": True, "models": ["M2", "M3b"], "items": 33392, "live_configured": True}, 0.01
        return 200, reply(shift=2 if self.shift_by_gap and body.get("gap_minutes", 0) > 1000 else 0), 0.1


def run(argv, client):
    lines = []
    code = demo.main(argv, client=client, out=lines.append)
    return code, "\n".join(str(x) for x in lines)


def test_single_request_prints_twenty_rows_labels_and_new_release_marks():
    client = FakeClient()
    code, text = run(["--user-id", "1"], client)
    assert code == 0
    assert text.count("ranker  ") + text.count("ranker\n") >= 18 and text.count("NEW RELEASE (UCB), shown 3 times before") == 2
    assert "SIMULATED" in text and "Server time 80.0 ms" in text and "Cold start: no" in text
    assert "Round trip from this machine: 100 ms" in text  # the fake client reports 0.1 s
    post = [c for c in client.calls if c[0] == "POST"][0][2]
    assert post["record_impressions"] is False and post["seed"] == 1  # a demo never changes the stored counts, and a rerun repeats


def test_compare_marks_the_titles_that_differ():
    code, text = run(["--user-id", "1", "--compare"], FakeClient(shift_by_gap=True))
    assert code == 0 and "2 of 18 ranked titles differ." in text and text.count("<- not in the other list") == 4


def test_m3b_sends_the_simulated_device():
    client = FakeClient()
    run(["--model", "M3b", "--device", "mobile"], client)
    assert [c for c in client.calls if c[0] == "POST"][0][2]["device"] == "mobile"


def test_errors_print_only_the_type_never_the_message():
    class Boom:
        def call(self, *a, **k):
            raise ValueError(CANARY)

    code, text = run([], Boom())
    assert code == 1 and text == "Request failed: ValueError" and "CANARY" not in text


def test_save_writes_the_same_text(tmp_path):
    target = tmp_path / "out.txt"
    code, text = run(["--save", str(target)], FakeClient())
    assert code == 0 and "Movie 1" in target.read_text(encoding="utf-8") and "https" not in target.read_text()


@real
def test_local_mode_runs_the_real_handler_and_shows_two_new_release_slots():
    code, text = run(["--local"], None)
    assert code == 0 and "this laptop" in text and text.count("NEW RELEASE (UCB)") == 2
    assert len([l for l in text.splitlines() if l[:2].strip().isdigit() and "ranker" in l or "NEW RELEASE" in l]) == 20


@real
def test_local_compare_matches_the_saved_demo_page():
    code, text = run(["--local", "--user-id", "137379", "--compare"], None)
    assert code == 0 and "2 of 18 ranked titles differ." in text  # reports/module9_demo.html, section A


@real
def test_unknown_user_is_a_clear_error():
    code, text = run(["--local", "--user-id", "99999999"], None)
    assert code == 1 and "not in the 20,000-user sample" in text
