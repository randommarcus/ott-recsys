# Web app: the recommender in a streaming-style page (Module 10)

A local web app that shows the recommendation engine at work, the way a streaming platform's home screen would. Every list comes live from the **same request-handling code that ran in AWS Lambda**, with the same models, the same 20,000 user records and the same data, running on this laptop. No cloud, no keys, no cost.

**Status:** complete (checkpoints W1 to W4). Without posters the page shows designed title cards.

## Run it

```bash
bash webapp/start.sh
```

This starts the server and opens http://127.0.0.1:8000 in your browser (or run `webapp/server.py` yourself and open that address). The server listens on this machine only (127.0.0.1), so nobody else on the network can reach it. Stop it with Ctrl+C.

## Posters (once, optional)

```bash
/home/sudu/ott-recsys/.venv/bin/python webapp/fetch_posters.py --dry-run
```
```bash
/home/sudu/ott-recsys/.venv/bin/python webapp/fetch_posters.py
```

The first command only counts (about 1,155 movies, about 39 MB). The second downloads the posters for every movie the six profiles can see, using your TMDB key from `.env` (read inside Python, never printed). It takes a few minutes and can be stopped and rerun. The images go to `data/processed/ml-25m_u20000_s42/webapp_posters/`, outside git. Restart the server afterwards.

## Using the page

1. **Who's watching?** Pick one of six profiles.
2. **Home screen:** the #1 pick as a hero banner, then the four rows below. Use the arrows (or scroll) to move along a row.
3. **Context controls (top right):** *When* switches between mid-session and a 3-day break; *Model* switches to the M3b device demo, which shows a SIMULATED device selector.
4. **New releases:** *Like* or *Pass* records SIMULATED feedback; the bandit updates and picks again. *Reset bandit* starts the counts from zero.
5. **Any card:** opens the details and "Why this title?", with all the clues the ranker saw.
6. **Search** (top bar): type at least two letters, use the arrow keys or the mouse, Enter opens the title. A title outside the person's 230 candidates is shown with a note that the ranker did not score it.
7. **About** explains what runs behind the page, what is simulated, and the credits.

A walk-through with what to say for each screen is in `reports/module9_demo_guide.md` (rung 0).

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
