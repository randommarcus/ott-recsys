# Demo guide: five ways to show the project

The service was removed from AWS and Zilliz after the measurements (checkpoint 6), so what can be shown depends on how much you prepare. Pick the highest rung you have time for; the lower rungs are the backups.

| Rung | What it shows | Needs | Prep time | Risk on the day |
|---|---|---|---|---|
| 0. Web app | A streaming-style home screen driven live by the same request handler, on the laptop (Module 10) | The laptop and a browser (posters downloaded once) | 1 minute | Very low |
| 1. Saved demo page | Lists from the live service on 2026-10-27 (sections A to D) | A browser | 2 minutes | None |
| 2. Local engine | The same request handler as Lambda, running on the laptop | The laptop only (no AWS, no Zilliz, no internet) | 0 minutes | Very low |
| 3. Cloud service | The real deployed Lambda, DynamoDB and Zilliz | Your AWS key, the Zilliz cluster, about 45 minutes | 45 to 60 minutes, the day before | Medium (network, cold start) |
| 4. Recorded backup | A screen recording or saved text of rung 2 or 3 | Anything that plays video or opens text | 5 minutes | None |

Rung 0 is the most visual; rungs 1, 2 and 4 are the backups. Add rung 3 only if the guide wants to see a running cloud service.

**What to say honestly about each rung.** Rung 0: "This page runs the same request-handling code that ran in AWS, on this laptop; the likes I click are simulated." Rung 1: "These lists came from live calls on 27 October; we saved the page and removed the service to stop costs." Rung 2: "This is the same request-handling code as in the cloud, running on the laptop with exact search instead of Zilliz." Rung 3: "This is the deployed service."

---

## Rung 0: the web app (Module 10)

**Start it** (from the project folder; it opens the browser by itself):
```bash
bash webapp/start.sh
```
Stop it with Ctrl+C. Posters need a one-time download first (`webapp/fetch_posters.py`, see `webapp/README.md`); without them the page shows designed title cards.

**A three-minute walk-through, with what to say:**

| Step | Do | Say |
|---|---|---|
| 1 | Pick **User 140080 (Action and Sci-Fi)** | "These are real MovieLens users from our sample, labelled by the genres they like more than average." |
| 2 | Point to the hero and **Top picks** | "The shortlist picks 230 of 33,392 films; the ranker orders them with 37 clues. This is exactly what the deployed service returned." |
| 3 | Click **Why this title?** on the hero | "These are the clues the ranker saw, in plain words. The score comes from 351 trees, so these are hints, not an exact breakdown." |
| 4 | Scroll to **New releases**, click **Like** on one | "New films have no ratings. The bandit tries them and learns; my click is SIMULATED feedback, not a real viewer." |
| 5 | Switch **When** to "After a 3-day break" | "The context changes the list a little: a new session, a different moment." |
| 6 | Point to **Popular right now** | "This is the simple baseline, the same for everyone. Our engine has to beat it, and on future data it did." |
| 7 | Optional: **Model** to M3b, **Device** to Mobile | "Device is simulated: we planted a rule to show the pipeline can carry it. It says nothing about real viewers." |
| 8 | Optional: **Search** "Toy Story", open it | "Search finds any title. If it is not in this person's shortlist, the ranker did not score it, and the page says so." |

---

## The demo script (rungs 2 and 3)

`scripts/demo_live.py` asks for one user and prints the 20 titles with every label the service attaches. It takes a few seconds, never changes the stored bandit counts and uses a fixed seed, so a rerun shows the same list. It prints no address, key or account number.

```bash
.venv/bin/python scripts/demo_live.py --local
```

Options that make a good three-command demo (add `--local` to each for rung 2; leave it off for rung 3):

| Command | What it shows | Say |
|---|---|---|
| `scripts/demo_live.py` | User 63: 18 ranked titles plus 2 new releases from the UCB bandit | "Eighteen come from the ranker. The last two are new releases chosen by the bandit. They were never shown before." |
| `scripts/demo_live.py --user-id 137379 --compare` | The same user mid-session and after a three-day break. Differences are marked. | "Only 2 of 18 titles change. The ranker reacts to time and session, but gently." |
| `scripts/demo_live.py --user-id 137379 --model M3b --device mobile` (then `--device tv`) | The SIMULATED device scenario | "Device is simulated. A planted rule makes mobile users like fewer dramas. This shows the pipeline carries device end to end, not what real viewers do." |

Cloud only: `--mode live` runs the live Zilliz vector search instead of the stored candidates (about 30 ms slower), and `--save build/demo_output.txt` also writes the text to a file you can keep as a backup.

Tips for the stage: increase the terminal font (Ctrl and the mouse wheel in Windows Terminal), run `clear` before each command, and have the three commands typed in a text file you can copy from.

---

## Rung 3: redeploy the cloud service (full steps)

**Cost and time.** Under 50 cents in total (the runbook's estimate for the DynamoDB writes; Lambda and Zilliz cost nothing while idle or on the free tier), about 45 to 60 minutes. Everything must be deleted afterwards (step 10). Do it the day before. Nothing here is run for you: you hold the credentials, and every command that changes the cloud is yours to run.

### 0. Check before you start (10 minutes)
- **Zilliz cluster.** Open the Zilliz Cloud console. If the free cluster shows as suspended, resume it. If it was deleted, create a new free cluster in the same Region and put the new address and key in your local `.env` (never in chat or in git).
- **`.env` values.** The file needs `ZILLIZ_URI`, `ZILLIZ_TOKEN` (full access, used by the load script) and `ZILLIZ_TOKEN_READONLY` (used by the function). The names are listed in `.env.example`.
- **AWS key.** Run the read-only check below. If it fails with an access or profile error, the `ott-dev` access key was deleted or expired: create a new key for the IAM user in the console and add it to the profile with `aws configure --profile ott-dev` in your own terminal.
```bash
.venv/bin/python scripts/aws_teardown.py
```
Every line should say `absent` and the last line `existing: 0`. If a line says `unverified`, a check could not be completed; read it before going on.

### 1. Create the DynamoDB tables (1 minute)
```bash
AWS_PROFILE=ott-dev .venv/bin/python scripts/cloudshell/load_dynamodb.py --region eu-central-1 --create-tables
```
### 2. Load the 20,000 user records (2 to 5 minutes)
```bash
AWS_PROFILE=ott-dev .venv/bin/python scripts/cloudshell/load_dynamodb.py --region eu-central-1 --load --dir build/dynamodb
```
### 3. Check the load
```bash
AWS_PROFILE=ott-dev .venv/bin/python scripts/cloudshell/load_dynamodb.py --region eu-central-1 --check --dir build/dynamodb
```
Expect 40 of 40 sample users read back.

### 4. Zilliz: dry run, then load (about 4 minutes)
```bash
.venv/bin/python scripts/load_zilliz.py
```
Expect three `integrity: ok` lines and `DRY RUN: nothing written`. Then:
```bash
.venv/bin/python scripts/load_zilliz.py --confirm LOAD-ZILLIZ
```
Expect three `loaded: ... rows ... ok` lines.

### 5. Check that search works (1 minute)
```bash
.venv/bin/python scripts/verify_zilliz.py --skip-write-test
```
Expect `PASS` for A1 and A2. (`--skip-write-test` is used because the free tier key can also write; this is a recorded decision.)

### 6. Store the Zilliz setting for the function
```bash
.venv/bin/python scripts/put_ssm_secrets.py --region eu-central-1
```
Expect `stored: yes`.

### 7. Create the Lambda function (1 minute)
```bash
AWS_PROFILE=ott-dev .venv/bin/python scripts/cloudshell/deploy_lambda.py --region eu-central-1 --zip build/lambda.zip create
```
One line saying the reserved concurrency was refused is expected and harmless. Everything else should say it succeeded.

### 8. Smoke test
```bash
AWS_PROFILE=ott-dev .venv/bin/python scripts/cloudshell/deploy_lambda.py --region eu-central-1 smoke --user-id 1
```
Expect status 200 for health, precomputed M2, precomputed M3b and live mode.

### 9. Try the demo script
```bash
.venv/bin/python scripts/demo_live.py
```
The first line should say `the deployed AWS Lambda` and `live search configured: yes`. Run it twice: the first call may take about 2 seconds (cold start), the second about a tenth of a second. Then try the three commands from the table above, and `--mode live`.

Save a backup now:
```bash
.venv/bin/python scripts/demo_live.py --save build/demo_output.txt
```
Also record the screen (rung 4) while you do it.

### Just before the presentation (10 minutes before)
Run `scripts/demo_live.py` two or three times so the function is warm. An idle function falls asleep after some minutes, and the first call afterwards takes about 2 seconds. Check that the internet works in the room, or tether to your phone.

### 10. Tear everything down afterwards
Dry run first (it changes nothing), then delete:
```bash
.venv/bin/python scripts/aws_teardown.py
```
```bash
.venv/bin/python scripts/aws_teardown.py --confirm DELETE-OTT
```
```bash
.venv/bin/python scripts/zilliz_teardown.py --confirm DROP-ZILLIZ
```
Finish with the dry run again. Both must end with `existing: 0` and no `unverified`. When the project is completely over, also delete the `ott-dev` access key and the Zilliz API keys (see `reports/module9_account_setup.md`).

### If something goes wrong
| Symptom | Likely cause and fix |
|---|---|
| `live search configured: no` | Step 6 (the Zilliz parameter) was not done or failed. Repeat it. |
| `live fallback` is not `none` in `--mode live` | Zilliz is not loaded, paused, or the key is wrong. The reply still works from the stored list. Check steps 0, 4 and 5. |
| `Request failed: ExpiredToken...` or a profile error | The AWS key or profile is wrong. Fix the profile (your own terminal). |
| `Request failed: http-404` | The user is not in the table. Use a user from the sample, for example 63 or 137379. |
| First call takes about 2 seconds | Normal cold start. Call it once more. |
| Anything unclear in a deploy step | Stop and send me the output. Do not edit the IAM policy by hand. |
| Cloud is not working on the day | Switch to rung 2 (`--local`), which needs nothing. |

---

## Rung 1: the saved demo page

```bash
cp reports/module9_demo.html /mnt/c/Users/sudar/Downloads/
```
Open the copy in a browser. It holds four sections: A (the same user mid-session and after a break: 2 of 18 titles differ), B (SIMULATED tv against mobile: 5.92, 3.50 and 6.67 dramas in the top 18), C (live search against precomputed: 16 of 18 shared) and D (the new-release slots under simulated feedback). The timings on the page are single requests (including the first connection for live search); the 91 ms and 122 ms in the report are medians over 200 warm requests.

## Rung 4: a recorded backup

- **Screen recording (Windows).** Press Win+Alt+R to start and stop the Xbox Game Bar recorder (or Win+G to open it). The video is saved in the Videos folder under Captures. In PowerPoint, Insert, then Screen Recording, records straight into a slide.
- **Saved text.** `--save build/demo_output.txt` writes the exact output. Keep a copy on your phone or in an e-mail to yourself.
- **Screenshots** of the demo page (sections A and B) and of the script output, placed at the end of the slides.
