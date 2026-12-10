# Abstract

Indian OTT platforms offer thousands of titles to viewers who decide within seconds what to watch. A good recommender can keep subscribers engaged, but it must be accurate, quick and cheap to run. This project, based on IBM Problem Statement 07, builds and tests an AI-driven, hyper-personalised recommendation engine with real-time context.

The engine works in stages. A two-tower neural network built in TensorFlow, supported by Sentence-BERT embeddings of movie descriptions stored in a Milvus vector database, finds 230 candidates for each user. An XGBoost ranker, fed by a Neural Collaborative Filtering score and context features (hour, day, session and a simulated device), orders them. An Upper Confidence Bound (UCB) bandit fills two reserved slots with new releases. The system was served on AWS Lambda with DynamoDB. We used a 20,000-user sample of MovieLens 25M with TMDB descriptions, split by time, compared every stage with tuned baselines, and wrote our predictions down before a single locked test.

The ranker improved the quality of the top 10 (NDCG@10) by about 18% over the two-tower order. The two-tower model found more of each user's future likes than item-based nearest neighbours. Context added less than 1%. In simulation, a tuned UCB bandit captured 94% of the possible gain from promoting new releases. A warm request took 91 ms and serving cost about ₹269 per million requests. For an Indian platform, the results favour investing first in a learned ranker, testing context before building around it, and proving the effect on retention with a live A/B test.

**Keywords:** recommender systems, OTT streaming, two-tower model, learning to rank, multi-armed bandit, serverless computing
