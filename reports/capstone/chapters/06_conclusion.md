# Chapter 6: Conclusion and Future Scope

We set out to build the hyper-personalised recommendation engine described in IBM Problem Statement 07 and to judge it the way a business would: against simple alternatives, on future data, with its cost and speed measured. This chapter answers the research questions, sets out recommendations and implications, states the limits of the study, and suggests where the work could go next.

## 6.1 Answers to the Research Questions

**RQ1. Does a two-stage recommender beat simpler methods on later data?** Yes, clearly. The two-tower model found 58.5% of each user's future likes in its top 200, against 53.8% for item-kNN and 35.4% for popularity, and it reached about twice as much of the catalogue as item-kNN. The XGBoost ranker, fed by two-tower, NCF, popularity and content signals, then improved the quality of the top 10 by about 18% over the two-tower order and beat a fixed blend of signals by about 15%. Both gains were pre-registered and held on the locked test set.

**RQ2. Does real-time context add measurable accuracy?** Only a little. All context features together raised NDCG@10 by 0.0013, less than 1%. Session features helped slightly, while hour and day of week did not help at all. A random simulated device added nothing, as it should, and a planted synthetic device effect was learned and then vanished when the device values were shuffled. Hence, the pipeline can use context, but this data contains little context signal.

**RQ3. Can a UCB bandit promote new releases at an acceptable cost, and can the system serve quickly and cheaply?** Yes, with qualifications. In simulation, a tuned UCB bandit captured 94% of the possible gain over random selection, far ahead of textbook UCB1 (43%) and somewhat ahead of Thompson sampling (87%), although it concentrated exposure on a few titles. Placing the two new-release slots at the end of the screen left the top 10 untouched. On AWS Lambda, a warm request took 91 ms at the median, and serving cost about ₹269 per million requests. Cold requests, at more than two seconds, remain the weak point.

**Table 6.1** Objectives and their status

| Objective (Chapter 1) | Status |
|---|---|
| 1. Candidate generation with a two-tower model and SBERT embeddings in Milvus | Achieved: two-tower in TensorFlow; SBERT content lane; vectors served from Zilliz Cloud (Milvus) |
| 2. Ranking with XGBoost, an NCF score and context | Achieved: 37-input ranker; NCF in TensorFlow |
| 3. UCB bandit for new releases | Achieved: tuned UCB (c = 0.2) on two reserved slots |
| 4. Evaluation against baselines on time-based splits, with pre-registered predictions | Achieved: five pre-registered claims, one locked test run |
| 5. Deployment on AWS Lambda and DynamoDB with measured latency and cost | Achieved: 400 timed requests, zero errors; deployment torn down afterwards |
| 6. Business case for an Indian OTT platform | Achieved: ROI model in Chapter 1, implications in Chapter 5 |
| 7. Demonstration web app with explanations | Achieved: four-row web app with a "Why this title?" panel; Docker image |

*Source: Prepared by the authors.*

## 6.2 Recommendations

For an Indian OTT platform considering a similar system, we recommend the following, in order of priority:

1. **Build the learned ranker first.** It gave the largest and most reliable gain, and it needs only data the platform already holds.
2. **Collect better context data before building context models.** Log local time, device and play sessions, then let a live test decide whether context earns its place.
3. **Reserve the bottom two slots of the first screen for new releases**, filled by a tuned bandit, and decide deliberately how evenly exposure should be spread across new titles.
4. **Serve precomputed candidates by default**, use live vector search only where freshness matters, and fix the cold start before scaling.
5. **Run a live A/B test before any rollout**, with viewing hours as the primary metric, guardrails on speed and catalogue coverage, and a long-term holdout to measure retention.

## 6.3 Theoretical Implications

The study adds three points to the literature reviewed in Chapter 2.

First, it supports the view that simple, tuned baselines are hard to beat by a wide margin (Ferrari Dacrema et al., 2021; Rendle et al., 2020). The two-tower model beat item-kNN, but by less than five points of recall. Most of the system's advantage came from the ranker's combination of signals, not from any single deep model.

Second, it adds evidence to the mixed picture on context (Raza & Ding, 2019; Kulkarni & Rodd, 2020). The synthetic device test gives a practical yardstick: even a strong planted effect moved NDCG@10 by only about 0.003. Hence, offline tests may simply be too blunt to detect modest real context effects, which strengthens the case for online experiments.

Third, it shows that the textbook UCB setting can be a poor choice when there are hundreds of arms, and that tuning the exploration constant on held-out data changes the verdict. The trade-off between earning and spreading exposure that we measured links bandit tuning to the fairness concerns raised by Jeunen and Goethals (2021).

Methodologically, the project shows that pre-registration and a locked test set are practical even in a student project. They cost some time, but they make the results far easier to trust.

## 6.4 Practical Implications

For managers, the main lesson is that the value of a recommender lies more in disciplined evaluation and good combination of signals than in the newest model. The serving costs are small; the people and the testing are what need budget.

For Indian platforms in particular, the content lane offers a way to place new regional titles that have no viewing history, provided the descriptions are good and the text model handles the language. The bandit offers content teams a transparent, tunable way to give new titles an audience. The phased rollout plan and the A/B design in Chapter 5 give a route from a prototype to a tested product, including the important point that a break-even churn effect is too small to measure directly on a platform of 1.5 crore subscribers.

## 6.5 Limitations

We see six main limitations.

1. **Ratings are not viewing.** MovieLens records ratings on a website, not plays. Our results predict likes, not clicks, watch time or renewals.
2. **The audience is not Indian.** MovieLens users are movie enthusiasts rating a mostly English-language catalogue. Indian viewers watch series and films in many languages, often on phones and shared TVs. The methods transfer; the exact numbers do not.
3. **Context data is weak.** Timestamps are in UTC, sessions are mostly rating sprees, and device is entirely simulated.
4. **The bandit is simulated.** It assumes that every shown title is rated and that like rates stay fixed. Real viewers ignore many recommendations, and tastes change.
5. **Offline is not online.** No result measures viewing hours, retention or revenue. The business case in Chapter 1 therefore rests on assumed churn effects, with a break-even point but no measured effect.
6. **The test measures known users.** The per-user split tests the next period for users already in the data. It does not test brand-new subscribers, and other users' later ratings can still appear in training.

## 6.6 Future Scope

Several extensions follow naturally from this work.

- **Real OTT logs.** Retrain and retest on viewing logs with plays, watch time, local time and real devices, ideally from an Indian platform. This is the single most valuable next step.
- **Indian languages.** Replace the English sentence model with a multilingual one so that the content lane works for regional titles.
- **Exact explanations.** Add TreeSHAP attributions (Lundberg et al., 2020) to the "Why this title?" panel, so that each clue gets an exact share of the score.
- **Series and episodes.** Extend the system from films to series, where "continue watching" and next-episode signals matter.
- **Fair exposure for new titles.** Test a bandit with a minimum number of impressions per title, or Thompson sampling, against tuned UCB in a live setting.
- **Faster serving.** Give the function a full processor core, prune the trees, and load data during start-up to remove the cold-start wait.
- **Large language models.** Explore conversational recommendation and generated explanations (Deldjoo et al., 2024), within the cost limits of an Indian platform.

## 6.7 Closing Remarks

The building blocks of a modern recommender are well known. What is rarer is an honest, end-to-end example that shows what they deliver together, what they cost, and where they fall short. This project offers one. The engine works, it is cheap to run, and its main gain comes from a learned ranker that any platform can build from data it already has. Whether that gain keeps subscribers from leaving is a question only a live test can answer, and we have set out how to ask it.
