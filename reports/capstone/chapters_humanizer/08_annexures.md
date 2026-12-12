# Annexures

## Annexure A: Repository

All code, tests, reports and documentation are in a public GitHub repository:

**https://github.com/randommarcus/ott-recsys**

The data and trained models are not in the repository, because they are large and can be rebuilt. MovieLens 25M can be downloaded from GroupLens, and the TMDB descriptions can be fetched with a free TMDB API key. No passwords, keys or account numbers are stored in the repository; automated tests check this.

**Table A.1** Structure of the repository

| Folder or file | Contents |
|---|---|
| `src/ott_recsys/` | The Python package: data loading and splits, baselines, content embeddings, two-tower model, NCF, ranker features and ranker, bandit, evaluation, test-lock guards |
| `src/ott_recsys/serving/` | The online request handler that ran on AWS Lambda, written with NumPy and the standard library only |
| `scripts/` | One script per step: building data, training each model, the single test run, serving artefacts, report figures |
| `tests/` | 397 automated tests (Annexure C) |
| `webapp/` | The local web app (server and browser page) |
| `infra/` | Cloud setup notes and IAM policy files (no account details) |
| `reports/` | Module reports, pre-registered predictions, test results, latency results, and this capstone report |
| `docs/API.md` | API documentation (summarised in Annexure B) |
| `Dockerfile` | Container image for the web app |
| `requirements.txt`, `requirements.lock.txt` | Python dependencies, with exact versions in the lock file |
| `PROGRESS.md` | A dated log of every module, decision and result |

*Source: Prepared by the authors.*

**Reproducing the main steps.** On a machine with Python 3.12 and the data in `data/raw/`:

1. `pip install -r requirements.lock.txt`
2. Build the 20,000-user sample and splits: `OTT_DATASET=ml-25m OTT_SAMPLE_USERS=20000 python scripts/run_module1.py`
3. Run the module scripts in the order listed in the project `README.md` (data, content, two-tower, NCF, ranker, bandit).
4. Run the tests: `pytest -q`
5. Start the web app: `python webapp/server.py`, or use Docker (Annexure B.3).

Every script uses fixed random seeds. The single locked test run cannot be repeated by design; its output is kept in `reports/module8_test_results.txt`.

**Table A.2** Main software versions

| Package | Version |
|---|---|
| Python | 3.12 |
| tensorflow-cpu | 2.20.0 |
| keras | 3.15.1 |
| xgboost | 3.4.1 |
| sentence-transformers | 6.2.0 |
| pymilvus | 3.0.2 |
| boto3 | 1.43.118 |
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pytest | 9.1.1 |
| python-docx | 1.2.0 |

*Source: requirements.lock.txt in the repository.*

## Annexure B: API Documentation

The recommender has two interfaces that share one request handler: the recommendation service that ran on AWS Lambda, and the local web app API. The full documentation is in `docs/API.md` in the repository. Every response that depends on simulated data carries a `labels` list that says so.

### B.1 Recommendation Service (AWS Lambda)

Access was through a Lambda Function URL that accepts only requests signed with AWS credentials. The function ran in the Frankfurt region (eu-central-1) and read from two DynamoDB tables: one for user records and one for the bandit's counts.

**Table B.1** Routes of the recommendation service

| Route | Purpose |
|---|---|
| `GET /health` | Status, available models and catalogue size |
| `POST /recommend` | Returns 20 titles: positions 1 to 18 from the ranker, positions 19 and 20 from the UCB bandit |
| `POST /feedback` | Records a SIMULATED like or dislike for a new release |

*Source: Prepared by the authors.*

**Table B.2** Request fields for POST /recommend

| Field | Type | Default | Meaning |
|---|---|---|---|
| user_id | integer | required | MovieLens user number |
| mode | text | precomputed | "precomputed" uses stored candidates; "live" builds them with vector search |
| model | text | M2 | "M2" (main ranker) or "M3b" (synthetic device demonstration) |
| device | text | none | SIMULATED device for M3b: tv, mobile, web or tablet |
| gap_minutes | number | 10 | Minutes between the user's last activity and the simulated request |
| record_impressions | true or false | true | Whether the bandit's picks count as impressions |

*Source: Prepared by the authors.*

An example request is `{"user_id": 63, "mode": "precomputed", "model": "M2", "gap_minutes": 10}`. The response contains the 20 items (position, movie ID, title, source and score), the labels, the simulated clock and the context derived from it, the time taken by each stage, and diagnostic counts. A bad request returns status 400 with a fixed message, such as "model must be M2 or M3b". An internal error returns status 500 with only the error type, so that no internal details leak.

### B.2 Web App API

**Table B.3** Routes of the local web app

| Route | Purpose |
|---|---|
| `GET /api/health` | Engine status |
| `GET /api/profiles` | The six sample viewer profiles |
| `GET /api/home` | The four home-screen rows for a user, model, simulated clock and device |
| `GET /api/explain` | The 37 clues the ranker saw for one title, with plain-language hints |
| `GET /api/movie` | Details of one movie |
| `GET /api/search` | Title search over the catalogue |
| `POST /api/feedback` | SIMULATED like or dislike for a new release |
| `POST /api/reset` | Clears the bandit's counts in memory |

*Source: Prepared by the authors.*

### B.3 Running with Docker

The `Dockerfile` builds a small image with Python 3.12, NumPy, pandas and pyarrow, and the project code. The data is mounted read-only when the container starts, so the image itself contains no data or keys. The container runs as an unprivileged user and publishes its port on the host's own address (127.0.0.1) only.

```
docker build -t ott-recsys-webapp .

docker run --rm -p 127.0.0.1:8000:8000 \
    -v "$(pwd)/data:/app/data:ro" ott-recsys-webapp
```

## Annexure C: Test Results

### C.1 Automated Tests

The project has 397 automated tests, written with pytest. All 397 passed on 10 December 2026. Table C.1 groups them by area.

**Table C.1** Automated tests by area

| Area | What the tests check | Tests |
|---|---|---|
| Data, sampling and splits | Sampling, labels, sessions, time-based splits, baselines | 29 |
| Content embeddings | Text building, centring, content search | 12 |
| Two-tower model | Training data, loss with popularity correction, retrieval, no use of test data | 26 |
| NCF | Model shape, negative sampling, fold-in of new likes | 17 |
| Ranker and context | Features use only past data, ranker training, context ladder | 16 |
| Bandit | UCB, Thompson sampling and other strategies; simulation; tuning on held-out data | 26 |
| Test lock and final run | The test data cannot be read during development; the final run cannot be repeated | 22 |
| Serving logic | NumPy tree evaluator matches XGBoost; request handling; response shape; demo | 51 |
| Security | No key, password or account number in any file or response; IAM permissions | 76 |
| Cloud scripts | AWS and Zilliz setup, upload and teardown scripts | 92 |
| Web app | Server routes, posters, labels on simulated elements | 24 |
| Report tools | Figure and report helper scripts | 6 |
| **Total** | | **397** |

*Source: Test run by the authors, pytest 9.1.1, 10 December 2026.*

### C.2 Pre-Registered Predictions Against Results

**Table C.2** Pre-registered predictions and results

| Study | Quantity | Predicted | Measured | Held? |
|---|---|---|---|---|
| Test run | P1 ranker gain (NDCG@10) | +0.006 to +0.022 | +0.0245 | No (larger) |
| Test run | P2 ranker without context gain | +0.005 to +0.020 | +0.0232 | No (larger) |
| Test run | P3 context gain | -0.002 to +0.004 | +0.0013 | Yes |
| Test run | P4 two-tower over item-kNN (Recall@200) | +0.03 to +0.07 | +0.0473 | Yes |
| Test run | P5a tuned UCB over UCB1 (SIMULATION) | More than +100 | +237.1 | Yes |
| Test run | P5b tuned UCB against Thompson (SIMULATION) | Within ±30 | +31.9 | No (just outside) |
| Latency study | Warm precomputed request, median | 8 to 30 ms | 91.1 ms | No (slower) |
| Latency study | Cold start of the function | 800 to 3,000 ms | 572 ms start-up | No (wrong quantity predicted) |
| Latency study | Connection set-up from India to Frankfurt | 100 to 400 ms | 492 ms | No (slower) |
| Latency study | Five other quantities | Ranges set in advance | Within range | Yes |

*Source: reports/module8_predictions_vs_actuals.md and reports/module9_latency_results.md in the repository.*

All predicted directions were right. Of the six test-run ranges, three held; of the eight latency ranges, five held. The misses are explained in Chapter 4.

### C.3 Deployment Check

The AWS deployment handled 400 timed requests, 10 forced cold starts and the demo with zero errors and zero fallbacks from live search to stored candidates. The NumPy tree evaluator matched XGBoost's own predictions on 200,000 real feature rows to within 0.0001 and gave the same top-20 order. After the measurements, every cloud resource was deleted, and a teardown check confirmed that nothing was left running.

**Docker image.** On 10 December 2026, the image was built with Docker 29.5 and started with the data mounted read-only. Its health check passed, and for two sample users its top 18 titles were identical to those of the same code run directly on the laptop. A request with an invalid model returned status 400, the explanation route returned all 37 clues, and the M3b responses carried their SIMULATED labels. The two new-release slots can differ between calls, because UCB breaks ties at random among new titles that have not been shown yet.
