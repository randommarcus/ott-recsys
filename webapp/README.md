# Web app: the recommender in a streaming-style page (Module 10)

A local web app that shows the recommendation engine at work, the way a streaming platform's home screen would. Every list comes live from the **same request-handling code that ran in AWS Lambda**, with the same models, the same 20,000 user records and the same data, running on this laptop. No cloud, no keys, no cost.

**Status:** checkpoint W1 (the server and its data endpoints, with tests). The page itself comes in W2, posters in W3.

## Run it

```bash
/home/sudu/ott-recsys/.venv/bin/python webapp/server.py
```

Then open http://127.0.0.1:8000. The server listens on this machine only (127.0.0.1), so nobody else on the network can reach it. Stop it with Ctrl+C.

## What the home screen shows

| Row | Where it comes from |
|---|---|
| Top picks for you | The ranker (M2): the 18 titles the deployed service would return |
| New releases for you | The UCB bandit (c = 0.2): its two picks first, then the other new releases on the shelf in UCB order. Likes come from the page's like/dislike buttons: **SIMULATED feedback, SIMULATION, NOT AN A/B TEST** |
| Because you liked … | People who liked the profile's most recent like also liked these (item-kNN on train and validation likes) |
| Popular right now | The popularity baseline, for comparison |

"Why this title?" shows the clues the ranker saw for one movie (37 for M2; 41 for M3b with the SIMULATED device), with plain-language hints. The hints describe the clues; they are not an exact breakdown of the score.

## Profiles

`profiles.json` holds six real MovieLens users from the sample, chosen by `pick_profiles.py` to lean towards six different genres (labels are the two genres each likes most above average). Likes come from the train and validation periods only; the test portion is never read.

## Honest labels

Request clock, device and bandit feedback are SIMULATED, as everywhere in the project. Movie details come from the local TMDB cache. This product uses the TMDB API but is not endorsed or certified by TMDB.
