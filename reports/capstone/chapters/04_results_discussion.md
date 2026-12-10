# Chapter 4: Results and Discussion

This chapter reports what the system achieved. We start with the five headline results, which were written down before the test data was opened. We then go through each stage of the system, map the results to the business KPIs from Chapter 1, and close with explainability, serving, the web app and a comparison with the literature.

One rule applies throughout. Only the five pre-registered results (P1 to P5) count as findings. The test run produced many other numbers, and some of their differences will look significant purely by chance when so many are computed at once. Hence, we treat those as supporting evidence, not as findings.

## 4.1 Headline Results

The final test covered 19,530 users with at least one like in their test period. On average, each of them liked 14.7 movies in that period. Table 4.1 lists the five headline claims, what we predicted, and what we measured.

**Table 4.1** Pre-registered headline results on the test set

| ID | Claim | Predicted | Measured (95% interval) | Verdict |
|---|---|---|---|---|
| P1 | M2 ranker beats the two-tower order (NDCG@10) | +0.006 to +0.022 | +0.0245 (+0.0229 to +0.0261) | Right direction, larger than predicted |
| P2 | M0 ranker, without context, beats the two-tower order (NDCG@10) | +0.005 to +0.020 | +0.0232 (+0.0217 to +0.0247) | Right direction, larger than predicted |
| P3 | Context adds little: M2 minus M0 (NDCG@10) | -0.002 to +0.004 | +0.0013 (+0.0004 to +0.0021) | Inside the range |
| P4 | Two-tower retrieves more than item-kNN (Recall@200) | +0.03 to +0.07 | +0.0473 (+0.0441 to +0.0505) | Inside the range |
| P5a | Tuned UCB (c = 0.2) beats textbook UCB1, likes per 1,000 impressions (SIMULATION) | More than +100 | +237.1 (+232.2 to +242.0) | Inside the range |
| P5b | Tuned UCB against Thompson sampling (SIMULATION) | Within ±30 | +31.9 (+27.9 to +35.9) | Just outside the range |

*Source: Computed by the authors; test run of 26 October 2026.*

![Chart 4.1 The headline results with 95% intervals. Left: test set. Right: bandit simulation, not an A/B test](../figures/chart4_1_headline.png)

*Source: Computed by the authors.*

Every predicted direction was right. Three of the six size ranges held (P3, P4 and P5a). We underestimated how much the ranker would gain (P1 and P2), and the margin of tuned UCB over Thompson sampling landed just outside our band (P5b). We report all six as they came out.

In plain words:

- **The ranker works.** M2 lifts NDCG@10 from 0.1383 to 0.1628, a relative gain of about 18%.
- **Context adds very little.** The gain from all context features together is real, since its interval excludes zero, but it is tiny: 0.8% of the score of the ranker without context.
- **The two-tower model is the better retriever.** It finds 58.5% of a user's future likes in its top 200, against 53.8% for item-kNN.
- **A tuned bandit earns far more than the textbook one.** In the simulation, tuned UCB earned 807 simulated likes per 1,000 impressions, against 570 for UCB1 (about 42% more) and 775 for Thompson sampling (about 4% more).

## 4.2 Candidate Generation Against Baselines

Chart 4.2 compares four ways of building the candidate list, searched over the full catalogue of 33,392 movies.

![Chart 4.2 Share of each user's future likes found in the top 200, test set. Orange bars count only likes on movies that had no likes in training](../figures/chart4_2_retrieval.png)

*Source: Computed by the authors.*

The two-tower model leads with a Recall@200 of 0.585, followed by item-kNN (0.538) and popularity (0.354). The content model on its own is weak (0.078). That is expected, because a plot description says less about a person's taste than the ratings of thousands of other people.

However, the orange bars show why content still earns its place. For likes on movies with no likes in training, every collaborative method scores exactly zero, because it has nothing to learn from. Content is the only method that finds any of them (0.022).

The calendar split, where real new releases exist, shows this more clearly. On validation, adding the 30-title content lane to the 200 two-tower candidates found 10.8% of users' likes on brand-new titles, against 0% for the two-tower model alone, without losing any hits on established titles. That figure is partly flattered by how "new" was defined, because the lane searches the same pool. Under a stricter definition (movies first rated after the cutoff), it was 9.5%, which we treat as the safer number. Both figures rest on only 360 to 420 users, so they are rough.

**Catalogue reach.** Table 4.2 shows how much of the catalogue each method puts in front of users. This was measured on validation data.

**Table 4.2** Catalogue coverage: share of the 33,392 movies that appear in at least one user's top 10 (validation)

| Method | Coverage@10 | Recall@200 |
|---|---|---|
| Popularity | 0.5% | 0.381 |
| Item-kNN | 6.6% | 0.584 |
| Two-tower (ID only) | 12.8% | 0.650 |
| Content (SBERT) | 34.9% | 0.089 |

*Source: Computed by the authors on the validation period, 18,530 users.*

Popularity shows everyone almost the same list: only about 150 different titles appear across all users' top 10. The two-tower model reaches about twice as much of the catalogue as item-kNN while also being more accurate. Content reaches the widest range, but at a large cost in accuracy. Hence, the design uses content as a small extra lane, not as the main engine.

## 4.3 Ranking Against Baselines

Chart 4.3 shows how different methods order the same 230 candidates. The scores are end to end: a liked movie that never made it into the 230 still counts against every method.

![Chart 4.3 End-to-end NDCG@10 on the test set when the same 230 candidates are ordered by different methods (95% intervals)](../figures/chart4_3_reranking.png)

*Source: Computed by the authors.*

Three points stand out.

**Simple rules hit a ceiling.** The two-tower order (0.1383) and a fixed 50/50 blend of two-tower and NCF scores (0.1410) are close. The trained ranker beats the blend by 0.0218, about 15%. A ranker learns how much to trust each signal for each kind of movie and user. A fixed blend cannot.

**NCF is weak alone but useful inside the ranker.** On its own, NCF orders the candidates worse than the two-tower model (0.1095 against 0.1383). Yet the ranker uses it well, because NCF captures long-term taste while the two-tower model focuses on recent likes. This matches the advice of Rendle et al. (2020): treat NCF as one signal, not as the final model. Refreshing NCF's user vectors with the latest likes added a further 0.0027 to M2.

**The screen gets better, not just the score.** Recall@20, the share of a user's future likes that make it onto a 20-title screen, rises from 0.188 with the two-tower order to 0.210 with M2, a relative gain of about 12%. Against popularity, M2 is better by 0.0768 NDCG@10 and 0.0990 Recall@20.

## 4.4 Does Context Help?

The IBM problem statement puts real-time context at the centre. Table 4.3 shows the context ladder from Chapter 3.

**Table 4.3** The context ladder on the test set (end-to-end NDCG@10)

| Model | Inputs added | NDCG@10 | Change (95% interval) |
|---|---|---|---|
| M0 | No context | 0.1615 | |
| M1 | Hour of day and day of week | 0.1597 | -0.0019 against M0 (-0.0026 to -0.0012) |
| M2 | Session features | 0.1628 | +0.0032 against M1 (+0.0022 to +0.0041) |
| M2 against M0 | All context (P3) | | +0.0013 (+0.0004 to +0.0021) |

*Source: Computed by the authors. Only the last row is a pre-registered finding.*

Interestingly, hour and day made the test result slightly worse, while the session features helped a little. This fits the exploratory analysis in Chapter 3: the like rate barely changes through the day, timestamps are in UTC, and most sessions are rating sprees rather than viewing sessions.

Device was tested twice, both times with SIMULATED values:

- **M3a**, with a random device unrelated to behaviour, added nothing on validation (+0.0001, interval -0.0010 to +0.0013). That is the right answer.
- **M3b**, with a planted device effect, learned it: +0.0029 on validation (+0.0018 to +0.0041). When the device values were shuffled between users, the gain disappeared (+0.0006, interval includes zero). **This is a synthetic device effect and a pipeline demonstration, not a finding.**

The synthetic test also gives a useful sense of scale. A fairly strong planted effect, which removed 60% of drama likes on simulated mobile requests, moved NDCG@10 by only about 0.003. Hence, a real device effect smaller than that would be very hard to see in an offline test like ours.

## 4.5 New Releases and the Bandit

*All numbers in this section come from a SIMULATION, NOT AN A/B TEST.*

The bandit simulation on the test window used 2,830 new releases and 43,064 real session starts between March 2017 and November 2019. Chart 4.4 shows the main set: 761 titles with at least five ratings in the window.

![Chart 4.4 Simulated likes per 1,000 new-release impressions, test window (SIMULATION, NOT AN A/B TEST)](../figures/chart4_4_bandit.png)

*Source: Computed by the authors.*

A strategy that already knew every title's true like rate (the "oracle") would earn 833 likes per 1,000 impressions. Picking new titles at random earns 372. Measured against that gap, tuned UCB captured 94% of the possible gain, Thompson sampling 87% and textbook UCB1 only 43%. Plain greedy selection got stuck early on titles that only looked good at first. The same order held on the smaller set of titles with at least 20 ratings and on the full set of 2,830.

There is a trade-off hidden in these numbers. Tuned UCB concentrates impressions on a few leading titles. Its exposure Gini coefficient, a measure of how unevenly impressions are spread (0 is perfectly even, 1 is all on one title), is 0.98, against 0.90 for Thompson sampling. Every title was shown at least once, but most impressions went to the leaders.

**The cost of the shelf.** Table 4.4 shows what the reserved slots cost the main ranking.

**Table 4.4** Cost of reserving slots for new releases (change against no reserved slots, test set)

| Placement | NDCG@10 | Recall@20 |
|---|---|---|
| 2 slots at the end (positions 19 and 20) | No change | -0.0138 |
| 3 slots at the end (positions 18 to 20) | No change | -0.0208 |
| 2 slots inside the top 10 (positions 5 and 10) | -0.0175 | -0.0138 |

*Source: Computed by the authors.*

Putting the two new-release slots at the end of the screen leaves the top 10 untouched and lowers Recall@20 by 0.0138, about 6.6% of what M2 achieves. Putting them inside the top 10 costs ranking quality directly. Hence, the bottom of the first screen is the cheaper place to promote new titles. We do not net the two sides into one number, because they are measured on different scales (simulated likes on new titles against real likes on established ones).

## 4.6 Mapping Results to Business KPIs

Table 4.5 returns to the KPIs set in Chapter 1 and records what was achieved.

**Table 4.5** Business KPIs: targets and results

| Business KPI | Offline measure | Target set in advance | Result | Status |
|---|---|---|---|---|
| Viewing from the first screen | NDCG@10 gain of the ranker over the two-tower order | +0.006 to +0.022 | +0.0245 (+18%); Recall@20 from 0.188 to 0.210 | Exceeded |
| Discovery of the catalogue | Recall@200 gain of two-tower over item-kNN | +0.03 to +0.07 | +0.0473; coverage@10 of 12.8% against 6.6% | Met |
| Value of context data | NDCG@10 gain from context | -0.002 to +0.004 | +0.0013 | Met (context adds little) |
| Audience for new releases | Likes per 1,000 impressions, tuned UCB against UCB1 (SIMULATION) | More than +100 | +237.1; 94% of the possible gain over random | Met |
| Retention and churn | Not measurable offline | Not applicable | Needs an A/B test (Chapter 5) | Open |
| Response time | Median server time on AWS Lambda | Reported as measured | 91 ms precomputed, 122 ms live | Interactive |
| Cost to serve | US$ per million requests | Reported as measured | About $2.90 (about ₹269) precomputed | Low |

*Source: Prepared by the authors.*

Four of the five measurable KPIs met or beat their targets, and the serving KPIs show an interactive, low-cost system. Retention, the KPI that drives the business case in Chapter 1, remains open. The ROI there assumed a cut in monthly churn of 0.05 to 0.30 percentage points, with a break-even at about 0.025 points. Our results show that the system improves the screen. Whether that improvement lowers churn by at least 0.025 points is exactly what a live test must show.

## 4.7 Explainability: Why a Title Was Recommended

A recommender that cannot explain itself is hard to trust, both for viewers and for the business teams that run it (Zhang & Chen, 2020). We added explanations in two ways.

**At the level of the model.** The ladder of rankers (Table 4.3) works as an explanation of where the gain comes from. Removing context costs almost nothing; removing the learned combination of two-tower, NCF, popularity and content signals costs about 18%. Hence, most of the value lies in combining signals the platform already has, not in new data.

**At the level of a single title.** The web app has a "Why this title?" panel (Figure 4.2). For any recommended title, it shows the ranker's score, the title's position in the two-tower shortlist, and plain-language hints such as "The NCF model expects you to like it". A fold-out lists all 37 inputs that the ranker saw for that title. The panel states openly that the score comes from 351 trees combining all of them, so the hints describe the clues and are not an exact breakdown of the score. Exact per-title attributions, using the TreeSHAP method of Lundberg et al. (2020), are a natural next step (Chapter 6).

## 4.8 Serving Performance and Cost

The whole system was deployed on AWS in Frankfurt and called from a laptop in India. It ran without errors: 400 timed requests, 10 forced cold starts and the demo, with zero failures and zero fallbacks. Like the test, the latency study had its predictions written down before it ran.

**Table 4.6** Measured latency, 200 warm requests per mode

| Measure | Precomputed mode | Live mode |
|---|---|---|
| Server time, median (95% interval) | 91.1 ms (85.9 to 96.4) | 121.9 ms (121.2 to 123.6) |
| Server time, 95th / 99th percentile | 118.5 / 121.7 ms | 144.2 / 163.9 ms |
| End to end from the laptop in India, median | 338 ms | 367 ms |
| Cold start: start-up plus first request, median | 0.6 s plus 1.5 s | 0.6 s plus 1.8 s |
| Peak memory | 204 MB of 1,024 MB | 220 MB of 1,024 MB |

*Source: Measured by the authors on AWS Lambda, eu-central-1, October 2026.*

![Chart 4.5 Where the server time goes: median time per stage, 200 warm requests per mode](../figures/chart4_5_latency.png)

*Source: Measured by the authors.*

The biggest surprise was where the time goes (Chart 4.5). We expected database and network calls to dominate. Instead, the ranker takes 78 of the 91 ms. On a laptop, scoring 230 candidates with 351 trees takes about 11 ms, but a Lambda function with 1,024 MB gets well under one full processor core. The live vector searches add about 31 ms at the median, and the DynamoDB read about 3 ms.

The predictions held for five of eight quantities. We expected 8 to 30 ms for a warm precomputed request and measured 91 ms, because we scaled the laptop timing too optimistically. The cold start was also misjudged: the function loads its data on the first request rather than during start-up, so a user who hits a cold function waits about 2.1 to 2.4 seconds.

**A re-check one month later.** On 27 November 2026, the same package was redeployed and measured again. The demo output was identical, but the service was slower: 109 ms at the median for precomputed requests and 136 ms for live ones, again with no errors. Almost all of the change was in the ranker, the one step that is pure computation. AWS does not promise the same processor from one month to the next, so computation-heavy steps vary between deployments. We report both runs; only the October run had pre-registered predictions.

**Live search quality.** The vector index in Zilliz is approximate: it gives up a little accuracy for speed. Chart 4.6 shows the effect of its search-level setting.

![Chart 4.6 Live search quality by Zilliz search level, 100 users](../figures/chart4_6_search_levels.png)

*Source: Measured by the authors.*

At the default level, live search returned 87% of the exact candidates. Quality rose up to level 5 and then stopped improving. At level 5, live mode shares about 93% of its top 18 titles with precomputed mode for the same user.

**Cost.** Using the published AWS prices (Amazon Web Services, n.d.-c, n.d.-f) and the measured memory and run time, Table 4.7 estimates the cost of serving.

**Table 4.7** Estimated serving cost per million home-screen requests

| Item | Precomputed mode | Live mode | Basis |
|---|---|---|---|
| AWS Lambda | About $1.87 | About $2.37 | 1 GB for about 100 ms (130 ms live), plus the request fee |
| DynamoDB | About $1.00 | About $1.00 | One user read; for about half the requests, a read of about 10 bandit counters and 2 updates |
| Vector search | None | Not estimated | Free cluster used; a production plan costs extra |
| **Total** | **About $2.90 (about ₹269)** | **About $3.40 (about ₹315) plus vector search** | At ₹92.77 per US dollar |

*Source: Computed by the authors from AWS published prices and measured durations.*

With the slower ranker of the November re-check, the precomputed cost rises to about $3.20 per million. For Platform X in Chapter 1, with about 540 million requests a month, serving costs about ₹1.45 lakh a month. That is about ₹17 lakh a year, against about ₹1.08 crore a year for the team that runs the system (Chapter 1). Simply put, servers are not where the money goes; people are.

## 4.9 The Web App as the Dashboard

The guidelines ask for a dashboard. For a recommender, the most useful "dashboard" is the product itself, seen through the eyes of a viewer, with the evidence one click away. Hence, we built a streaming-style web app that runs the same request handler that ran on AWS Lambda, on the laptop, with no cloud costs or keys (Figure 4.1).

![Figure 4.1 The web app home screen for a sample user. Rows from the top: the ranker's top picks, new releases chosen by the UCB bandit, item-kNN suggestions, and the popularity baseline](../figures/fig4_1_webapp_home.png)

*Source: Screenshot of the authors' web app. Posters and descriptions from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.*

The home screen has four rows, each built by a different part of the system:

1. **Top picks for you:** positions 1 to 18 from the M2 ranker.
2. **New releases for you:** the two reserved slots, chosen by tuned UCB. Viewers can press Like or Pass. These reactions are SIMULATED feedback that updates the bandit's counts in memory, so a reviewer can watch the bandit learn.
3. **Because you liked:** item-kNN suggestions based on one past like, shown for contrast.
4. **Popular right now:** the popularity baseline, the same for everyone, so that the reviewer can see what personalisation adds.

The controls at the top work like dashboard filters. "When" moves the simulated request clock (for example, mid-session against after a three-day break), and "Model" switches between M2 and the synthetic M3b with a SIMULATED device. Every simulated element carries a yellow label on screen. For one sample user, moving from mid-session to a three-day break changed 2 of the 18 ranked titles, which is the session context at work. In the synthetic device scenario, M3b showed on average 5.9 drama titles without comedy in the top 18 on a simulated TV and 3.5 on a simulated phone, across 40 users. That is the planted effect, visible end to end, and it says nothing about real viewers.

![Figure 4.2 The "Why this title?" panel for the top pick](../figures/fig4_2_webapp_why.png)

*Source: Screenshot of the authors' web app. Poster and description from TMDB.*

Figure 4.2 shows the explanation panel described in Section 4.7. For an operations team, the same app answers practical questions quickly: what does a given user see, why does a title rank where it does, how does the bandit react to feedback, and how different is the personalised screen from the popular list.

## 4.10 Comparison with the Literature

Our results agree with the literature in most places and add some useful detail.

- **Two stages work.** The gain from a learned ranker on top of a fast retriever matches the design logic of Covington et al. (2016). Our numbers show that the gain comes from combining existing signals rather than from new data.
- **NCF is best used as a feature.** Like Rendle et al. (2020), we found that NCF alone is weaker than a dot-product model. Unlike a head-to-head comparison, our ranker shows that NCF still adds value as an input.
- **Strong baselines matter.** Item-kNN came within 0.05 Recall@200 of the two-tower model. This supports the warning of Ferrari Dacrema et al. (2021) that tuned simple methods are hard to beat by a wide margin.
- **Context is domain-dependent.** The small gain from context echoes the mixed findings in the reviews of Raza and Ding (2019) and Kulkarni and Rodd (2020). Like Ludewig et al. (2021), we found that simple session signals carried most of the context value.
- **Tuned exploration beats textbook settings.** The large gain of tuned UCB over UCB1 fits the observation of Silva et al. (2022) that bandit settings must be adapted to the number of arms and the reward scale. The concentration of exposure we measured connects to the concerns about fair exposure raised by Jeunen and Goethals (2021).
- **Serverless has a cold-start cost.** Our 2.1 to 2.4 second cold requests match the main weakness of serverless inference noted by Aslani and Ghobaei-Arani (2025).

## 4.11 Summary

The system answers its first research question clearly: the two-stage design beats every simple baseline, and the learned ranker is the biggest single source of gain. The second question has a clear but modest answer: on this data, context adds less than 1%. The third question gets a qualified yes: a tuned UCB bandit surfaces new releases well in simulation at a small, measurable cost, and the whole system serves a request in about a tenth of a second at under ₹300 per million requests. The next chapter asks what these results mean for a real Indian OTT platform.
