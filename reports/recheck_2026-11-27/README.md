# Re-check of the deployed service, 27 November 2026

One month after the original measurements (27 October 2026), the serving stack was redeployed from the same files and measured again, the day before the presentation. Run by the project owner from the laptop with the `ott-dev` profile, eu-central-1 (Frankfurt), Lambda 1,024 MB, Zilliz free cluster at search level 5.

**What was the same:** the Lambda package (`build/lambda.zip`, identical serving code), the 20,000 user records (all four export files matched their checksums), the Zilliz vectors, the 200 study users (same seed) and the committed predictions file (`reports/module9_latency_predictions.md`, sha256 02c88aa456f6).
**What was not re-run:** the one-time test evaluation (Module 8). The test set can be opened only once; its results stand as reported.

This is a re-check reported next to the original numbers, not in place of them.

## Speed: October against today

| Measure (server time unless stated) | 27 October | 27 November |
|---|---|---|
| Precomputed, median [95% interval] | 91.1 ms [85.9, 96.4] | 109.0 ms [106.9, 111.1] |
| Precomputed, p95 | 118.5 ms | 128.0 ms |
| Live, median [95% interval] | 121.9 ms [121.2, 123.6] | 136.1 ms [134.0, 140.8] |
| Live, p95 | 144.2 ms | 166.6 ms |
| Live minus precomputed (medians) | 30.7 ms | 27.0 ms |
| Ranker stage, median (precomputed / live) | 77.8 / 76.1 ms | 90.9 / 88.3 ms |
| Zilliz search stage, median (live) | 34.4 ms | 35.8 ms |
| DynamoDB user read, median | 3.2 ms | 3.7 ms |
| Cold start: Init Duration, median | 572 ms | 593 ms |
| Cold start: first request, median | 1,710 ms | 1,650 ms |
| Max memory used | 220 MB | 216 MB |
| Laptop end-to-end, precomputed median | 338 ms | 359 ms |
| Laptop TCP+TLS connect, median | 492 ms | 476 ms |
| Errors / live fallbacks (400 warm requests) | 0 / 0 | 0 / 0 |
| Predictions inside their range | 5 of 8 (L1, L5, L7 missed) | 5 of 8 (the same three missed) |

**Reading.** Everything except the ranker is within a millisecond or two of October. The ranker stage, which is pure computation, is about 13 ms (17%) slower, and that explains most of the change in total time. At 1,024 MB Lambda gives the function less than one processor core, and AWS does not promise the same processor or the same share of it from one day to the next, so CPU-bound work varies between deployments. This supports the earlier suggestion to test 1,769 MB (one full core) as a separate experiment.

**Bandit stage.** Its median moved from 0.1 ms to 4.0 ms (precomputed). This is not a real change in the design: 98 of the 200 users have new releases to choose from, which costs one DynamoDB batch read of about 4 ms; the other 102 skip it (about 0.1 ms). With the split this close to half, the median can land on either side; brief CPU pauses at a fractional core can tip it. The study saves only summary statistics, so the exact cause cannot be shown request by request.

**Cost.** Using the report's method (Table 6.1) with today's slower median, the Lambda part rises from about $1.87 to about $2.20 per million precomputed requests, so the total becomes about **$3.20 per million** (October: about $2.90). Same US East prices; an estimate, not a bill.

**Same-day repeat.** A shorter repeat later the same day (100 users, no cold starts; `latency_quick_100users.json`) gave 104.6 ms [101.6, 112.9] precomputed and 138.7 ms [136.3, 140.9] live, with the ranker at 89.9 and 93.5 ms and again 0 errors and 0 fallbacks. The slowdown is steady within this deployment, not a passing blip.

**Idle test.** `scripts/demo_live.py` shortly after the repeat: warm (`Cold start: no`, 124 ms server time). The same command after 60 minutes with no requests: `Cold start: yes`. AWS had shut the idle function down, so the first request again waited for start-up and model loading (about 2 seconds in the cold-start measurements; the printed 198.5 ms server time covers the request only). AWS does not publish how long an idle function is kept. For a live demo: warm the service up shortly before (within about 10 minutes), and expect a cold start after a long pause.

## Demo: identical to October

| Demo page result | 27 October | 27 November |
|---|---|---|
| A: titles that change after a 3-day break (of 18) | 2 | 2 |
| B: drama-without-comedy titles in the top 18 (40 users): M3b tv / M3b mobile / M2 | 5.92 / 3.50 / 6.67 | 5.92 / 3.50 / 6.67 |
| C: live and precomputed top 18 overlap | 16 of 18 | 16 of 18 |
| D: new-release impressions in 200 simulated requests / simulated like rate | 145 / 40% | 145 / 40% |

`scripts/demo_live.py` against the deployed function: user 63 got 18 ranked titles plus 2 new releases from the UCB bandit; user 137379 mid-session against after a 3-day break gave "2 of 18 ranked titles differ" (the same titles as the page); the SIMULATED-mobile M3b list was identical to the saved page; live mode had no fallback.

## Files
- `latency_results.json`: the full speed study (same format as `../module9_latency_results.json`).
- `latency_quick_100users.json`: the same-day repeat (100 users, no cold starts).
- `demo.html`, `demo.json`: the regenerated demo page and its summary.
- `demo_live_user63.txt`, `demo_live_compare.txt`, `demo_live_m3b_mobile.txt`, `demo_live_live.txt`: the demo script's printouts.

Request clock, device and bandit feedback are SIMULATED, as everywhere in the project.
