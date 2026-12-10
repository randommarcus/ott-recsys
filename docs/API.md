# API documentation

The recommender has two HTTP interfaces that share one request handler (`src/ott_recsys/serving/handler.py`):

1. **Recommendation service**: the AWS Lambda function used for the latency and cost study (Module 9). It was torn down
   after the measurements; the same code runs locally through the web app.
2. **Web app API**: the local server in `webapp/server.py` (Module 10), which wraps the same handler and adds what the
   browser page needs (movie details, explanations, search).

All responses are JSON. Every response that depends on simulated data carries a `labels` list that says so:

- the request clock is SIMULATED (MovieLens ends in 2019): clock = the user's last recorded activity + a chosen gap;
- device is SIMULATED; model M3b reacts to a planted synthetic effect ("Synthetic device effect, pipeline demonstration, not a finding");
- new-release feedback is SIMULATED ("SIMULATION, NOT AN A/B TEST").

Errors never echo internal messages: a bad request returns `400 {"error": "<fixed message>"}`, an internal failure
returns `500 {"error": "internal error", "type": "<exception type name>"}`.

---

## 1. Recommendation service (AWS Lambda)

Access: Lambda Function URL with `AuthType AWS_IAM`, so every request must be signed with AWS credentials (SigV4).
Region used: eu-central-1. Storage: DynamoDB tables `ott-users` (user records) and `ott-bandit` (new-release counts).

### GET /health

Response `200`:

```json
{"ok": true, "models": ["M2", "M3b"], "items": 33392, "live_configured": true}
```

### POST /recommend

Returns 20 titles: positions 1 to 18 from the XGBoost ranker, positions 19 and 20 chosen by the UCB bandit (c = 0.2)
from the user's eligible new releases (released before the request clock, within 365 days). If no new release is
eligible, all 20 positions come from the ranker.

Request body:

| Field | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `user_id` | integer | yes | | MovieLens user number (one of the 20,000 sampled users) |
| `mode` | string | no | `precomputed` | `precomputed`: stored 230 candidates; `live`: build candidates with two vector searches |
| `model` | string | no | `M2` | `M2` (main ranker) or `M3b` (synthetic device demonstration) |
| `device` | string | for M3b | | SIMULATED device: `tv`, `mobile`, `web` or `tablet` |
| `gap_minutes` | number | no | 10 | Minutes between the user's last activity and the simulated request (0.5 to 525,600) |
| `record_impressions` | boolean | no | true | Count the bandit's picks as impressions |
| `seed` | integer | no | | Random seed for bandit tie-breaks (for repeatable tests) |

Example request:

```json
{"user_id": 63, "mode": "precomputed", "model": "M2", "gap_minutes": 10}
```

Response `200` (shortened):

```json
{
  "user_id": 63, "mode": "precomputed", "model": "M2", "device_simulated": null,
  "items": [
    {"position": 1, "movie_id": 96588, "title": "Pitch Perfect (2012)", "source": "ranker", "new_release_lane": false, "score": 0.227},
    {"position": 19, "movie_id": 0, "title": "...", "source": "bandit UCB c=0.2", "new_release_lane": true, "score": 0.0,
     "arm_impressions_before": 0, "arm_simulated_likes_before": 0}
  ],
  "labels": ["Request clock is SIMULATED: ...", "SIMULATION, NOT AN A/B TEST: arm counts include SIMULATED feedback"],
  "clock": {"last_activity_ts": 0, "gap_minutes": 10, "request_ts": 0, "hour_utc": 20, "day_of_week": 3, "in_session": true},
  "timings_ms": {"user_read": 3.2, "search": 0.0, "features": 1.8, "ranker": 77.8, "bandit": 0.1, "server_total": 91.1},
  "diagnostics": {"cold_start": false, "candidates_in": 230, "candidates_released": 228, "main_eligible": 200,
                  "bandit_arms_eligible": 12, "searches": 0, "truncated_main": false, "fallback": false}
}
```

(The first item is the real top pick for user 63; the bandit item, timestamps and timings are illustrative.)

Response fields:

| Field | Meaning |
|---|---|
| `items[]` | The 20 recommendations in display order: `position`, `movie_id`, `title`, `source` (`ranker` or the bandit), `new_release_lane`, `score` |
| `labels` | Plain-language labels for every simulated element in this response |
| `clock` | The simulated request time and the context derived from it (UTC hour, day of week, whether mid-session) |
| `timings_ms` | Time per stage inside the function, and the server total |
| `diagnostics` | Candidate counts, number of vector searches, whether live search fell back to stored candidates |

Errors (`400`): `user_id (integer) is required`; `mode must be precomputed or live`; `model must be M2 or M3b`;
`M3b needs a SIMULATED device: tv, mobile, web or tablet`; `gap_minutes must be a number`;
`gap_minutes must be between 0.5 and 525600`.

### POST /feedback

Records a SIMULATED like or dislike for a new-release title, which updates the bandit's counts.

| Field | Type | Meaning |
|---|---|---|
| `arm_id` | integer | Catalogue index of a new-release (cold) title |
| `reward` | 0 or 1 | 1 = simulated like, 0 = simulated dislike |

Response `200`: `{"ok": true, "labels": ["SIMULATION, NOT AN A/B TEST: this like/dislike is SIMULATED"]}`

---

## 2. Web app API (local)

Start: `python webapp/server.py` (or the Docker image, see the `Dockerfile`), then open `http://127.0.0.1:8000`.
The server listens on 127.0.0.1 only. It uses an in-memory store instead of DynamoDB and exact NumPy search instead of
Zilliz, so it needs no keys and makes no network calls.

| Method and path | Parameters | Returns |
|---|---|---|
| `GET /api/health` | | Engine status, models, catalogue size, number of profiles and posters |
| `GET /api/profiles` | | The six "Who's watching?" sample profiles |
| `GET /api/home` | `user`, `gap` (minutes, default 10), `model` (`M2` or `M3b`), `device` (M3b only), `record` (0 or 1) | Four rows: `top_picks` (ranker, positions 1 to 18), `new_releases` (UCB bandit), `because_you_liked` (item-kNN), `popular_now` (popularity baseline); plus `clock`, `labels`, `engine_timings_ms`, `diagnostics` |
| `GET /api/explain` | `user`, `movie`, `gap`, `model` | The 37 clues the ranker saw for one title in this request, with plain-language hints |
| `GET /api/movie` | `id` | Title, year, genres and TMDB description for one movie |
| `GET /api/search` | `q` | Title search over the whole catalogue |
| `POST /api/feedback` | body `{"user": 63, "movie": 1234, "reward": 1}` | SIMULATED like (1) or dislike (0) for a new release; updated counts |
| `POST /api/reset` | | Clears the in-memory bandit counts |

Example:

```
GET /api/home?user=63&gap=10&model=M2&record=1
```

returns `{"user": 63, "rows": [{"id": "top_picks", "title": "Top picks for you", "kind": "ranker", "items": [...]}, ...],
"labels": [...], "clock": {...}, "engine_timings_ms": {...}, "credit": "This product uses the TMDB API but is not endorsed or certified by TMDB."}`.

---

## 3. Running with Docker

```
docker build -t ott-recsys-webapp .
docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd)/data:/app/data:ro" ott-recsys-webapp
```

The image contains code only (Python 3.12, NumPy, pandas, pyarrow). The data folder, produced by the project scripts,
is mounted read-only. The container runs as an unprivileged user and publishes the port on the host's 127.0.0.1 only.

On Windows with Docker Desktop but without WSL integration, the WSL folder cannot be mounted directly. Copy the files the web
app reads (`data/processed/ml-25m_u20000_s42/{movies.parquet, links.parquet, serving/, webapp_posters/}` and `data/raw/tmdb/`)
to a Windows folder with the same layout and mount that folder at `/app/data` instead.
