# Executive Summary

**The problem.** India has about 60 crore OTT users, but margins are thin and viewers switch services easily. Every platform carries a large catalogue that viewers cannot browse fully, so the first screen decides much of what gets watched. IBM Problem Statement 07 asks for an AI-driven, hyper-personalised recommendation engine that uses real-time context, handles new releases and serves recommendations in the cloud.

**What we built.** We built a working engine in four parts:

- **Candidate generation:** a two-tower neural network in TensorFlow, plus a content lane that uses Sentence-BERT embeddings of movie descriptions stored in a Milvus vector database (Zilliz Cloud). It narrows 33,392 movies down to 230 candidates per user.
- **Ranking:** an XGBoost ranker with 37 inputs, including a Neural Collaborative Filtering score and context (hour, day, session, and a clearly labelled simulated device). It picks the best 18 titles.
- **New releases:** a UCB multi-armed bandit that fills two reserved slots with new titles.
- **Serving:** AWS Lambda with DynamoDB, plus a local web app with a "Why this title?" panel and a Docker image.

**How we tested it.** We used a 20,000-user sample of MovieLens 25M (3.1 million ratings) with descriptions from TMDB. Data was split by time, never at random. Every model was compared with tuned simple baselines. Five headline predictions were written down before the test data was opened, and the test was run exactly once.

**What we found.**

- The learned ranker improved the quality of the top 10 by about 18% and raised the share of a user's future likes on the first screen from 18.8% to 21.0%.
- The two-tower model found 58.5% of future likes in its top 200, against 53.8% for item-based nearest neighbours, and reached twice as much of the catalogue.
- Real-time context added less than 1% on this data.
- In simulation, a tuned UCB bandit captured 94% of the possible gain from promoting new releases, against 43% for the textbook version.
- A warm request took 91 ms on AWS Lambda. Serving cost about ₹269 per million requests, or about ₹1.45 lakh a month for a platform with 1.5 crore subscriptions.

**The business case.** For an illustrative Indian platform with 1.5 crore subscriptions, the system costs about ₹6 crore over three years. It breaks even if it cuts monthly churn by just 0.025 percentage points. In the base scenario (a cut of 0.15 points), the three-year return is about 500% and payback comes in month 12. These returns depend on an assumed churn effect, which only a live test can confirm.

**Recommendations.** Build the learned ranker first; collect real context data before building context models; reserve the bottom two slots of the first screen for new releases; serve precomputed recommendations by default; and run a live A/B test, with viewing hours as the primary metric and a long-term holdout for retention, before any rollout.
