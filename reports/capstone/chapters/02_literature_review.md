# Chapter 2: Review of Literature

## 2.1 Approach to the Review

Recommender systems sit where computer science meets marketing. Hence, we read in both directions. On the technical side, we looked at how recommenders find, rank and serve titles. On the business side, we looked at why people subscribe to OTT services, why they leave, and what recommendations actually do to their behaviour.

We searched the ACM Digital Library, IEEE Xplore, ScienceDirect, SpringerLink and Google Scholar for the years 2019 to 2026, using terms such as "two-tower retrieval", "context-aware recommendation", "multi-armed bandit recommendation", "offline evaluation", "OTT subscription India" and "video streaming continuance". We then followed the references of the most cited surveys backwards. A few older papers are included because they define methods we used directly, for example the UCB algorithm (Auer et al., 2002) and the NDCG metric (Järvelin & Kekäläinen, 2002). Every reference was checked against its DOI record before it went into this report.

We grouped the literature into nine themes. They follow the order of the system itself, from the data to the business outcome:

1. Collaborative filtering and matrix factorization.
2. Deep learning recommenders, including two-tower models and NCF.
3. Content signals and sentence embeddings.
4. Learning to rank with gradient-boosted trees, and explainability.
5. Context-aware and session-aware recommendation.
6. Multi-armed bandits and the cold-start problem.
7. Evaluation practice.
8. Serving at scale.
9. Industry practice and the OTT consumer in India.

Table 2.1 at the end of the chapter summarises the studies that shaped our design most.

## 2.2 Collaborative Filtering and Matrix Factorization

Collaborative filtering rests on a simple idea. If two people liked the same titles in the past, they will probably like similar titles in the future. Hence, the system does not need to know anything about the titles themselves. It only needs the history of who liked what.

The best-known form is matrix factorization. Koren et al. (2009) described how the method won the Netflix Prize. It represents every user and every title as a short list of numbers, called latent factors, and predicts a rating from how well the two lists match. The paper also showed how to add user and item biases and changes over time. Simply put, matrix factorization turned a huge and mostly empty table of ratings into something a computer could learn from.

Matrix factorization is still a strong baseline. Rendle et al. (2020) revisited the comparison between neural collaborative filtering and a plain dot product of user and item factors. They found that a well-tuned dot product beat the neural version, and argued that a neural network finds it surprisingly hard to learn a simple dot product. Ferrari Dacrema et al. (2021) went further. They tried to reproduce a set of neural recommendation papers from top conferences and found that only some of them could be reproduced at all, and that most of those were beaten by simple, well-tuned methods such as nearest-neighbour approaches.

These two papers shaped our evaluation more than any other. Because of them, we compared every model against simple baselines, including popularity and item-based k-nearest neighbours (item-kNN), and we tuned those baselines properly before drawing conclusions.

Collaborative filtering remains popular for movies in particular. For example, Li and Xia (2024) combined alternating least squares, a matrix factorization method, with a deep learning model for movie recommendation. However, collaborative filtering has two known weaknesses. It cannot place a title that nobody has rated yet (the cold-start problem), and it tends to favour titles that are already popular. Fleder and Hosanagar (2009) showed early on that recommenders built on past sales can reduce the diversity of what a market buys. Later, a randomized field experiment by Lee and Hosanagar (2019) found that collaborative filtering made individual users consume a wider range of products, while the market as a whole became more concentrated on popular items. Both weaknesses matter for an OTT platform that spends heavily on new and niche content.

## 2.3 Deep Learning Recommenders: Two-Tower Models and NCF

Deep learning entered recommendation in a big way around 2016. Zhang et al. (2019) surveyed the field and grouped the approaches by the type of neural network used. Two designs from this period matter most for our project.

### 2.3.1 Two-Stage Systems and the Two-Tower Model

Covington et al. (2016) described the YouTube recommender, which split the work into two stages. A candidate generation network first picks a few hundred videos out of millions. A ranking network then orders those few hundred with richer features. This split is now standard practice, because a detailed model is too slow to score a whole catalogue, whereas a simple model is too crude to order the final list.

The most common candidate generator today is the two-tower model. One neural network (a tower) turns the user into a vector, and another turns each title into a vector. The score is the dot product of the two. Since the title vectors can be computed in advance, finding the best titles for a user becomes a nearest-neighbour search, which is very fast. Yi et al. (2019) trained such a model for YouTube using the other items in each training batch as negative examples, and corrected the bias this creates against popular items. Yang et al. (2020) mixed in-batch negatives with randomly sampled ones, and Wang, Zhu, and He (2021) reused item vectors from recent batches to get more negatives at little cost. Huang et al. (2020) applied the same idea of embedding-based retrieval to search at Facebook.

We used a two-tower model, written in TensorFlow, as our main candidate generator, trained with in-batch negatives and the same popularity correction as Yi et al. (2019).

### 2.3.2 Neural Collaborative Filtering

He et al. (2017) proposed Neural Collaborative Filtering (NCF). Instead of a fixed dot product, NCF passes the user and item vectors through a neural network that can learn more complex interactions. The paper combined a generalised matrix factorization part with a multi-layer network and reported gains on two public datasets, one of them MovieLens.

As noted above, Rendle et al. (2020) questioned whether NCF beats a tuned dot product. Hence, we did not use NCF as a recommender on its own. We used its score as one input to the ranker, and let the ranker decide how much weight it deserves. This turned out to be the right call (Chapter 4).

### 2.3.3 Lessons from Industry and Newer Directions

Steck et al. (2021) shared Netflix's experience with deep learning. Their main lesson was that deep models helped once they were given many different kinds of input beyond user and item identifiers, and that offline gains did not always carry over to online tests. Mu and Wu (2023) combined text, images and ratings in a multimodal movie recommender. More recently, large language models have entered the field. Deldjoo et al. (2024), Zhao et al. (2024) and L. Wu et al. (2024) review how generative models and large language models are being used to recommend, explain and converse. These models are promising but expensive to run per request, and they fall outside the cost limits of this project. We return to them under future scope.

## 2.4 Content Signals and Sentence Embeddings

Content-based recommendation uses what a title is about, such as its genre, cast or plot, instead of who watched it. Lops et al. (2019) describe a shift in this area from hand-made features towards rich item descriptions processed with modern text models. Deldjoo et al. (2020) surveyed recommenders that use multimedia content such as text, audio and video, and noted that content is especially useful when interaction data is thin. That is exactly the case for a new release.

Modern text models start with BERT (Devlin et al., 2019), a language model pre-trained on large amounts of text. BERT is accurate but slow when it has to compare many pairs of sentences. Reimers and Gurevych (2019) solved this with Sentence-BERT (SBERT), which turns each sentence into a single vector so that similar meanings end up close together. Comparing two texts then takes a quick vector calculation instead of a full pass through BERT. Hou et al. (2022) went a step further and used text-based item representations to transfer recommendation knowledge across domains.

We used an SBERT model to turn TMDB plot descriptions into vectors and stored them in a Milvus vector database. These vectors feed a "content lane" of up to 30 extra candidates, so that a title with no ratings can still be found by users whose tastes match its description.

## 2.5 Learning to Rank with Gradient-Boosted Trees

Once the candidates are found, they must be put in order. This is a learning-to-rank problem: the model learns to place the titles a user will like above those the user will not.

Ranking quality is usually measured with Normalized Discounted Cumulative Gain (NDCG), proposed by Järvelin and Kekäläinen (2002). NDCG gives more credit for a relevant title at position 1 than at position 10, which mirrors how people scan a screen. We use NDCG@10 as our main ranking measure.

Gradient-boosted decision trees are a common choice for ranking with many mixed features. XGBoost, introduced by Chen and Guestrin (2016), builds hundreds of small decision trees, each correcting the errors of the ones before. It handles missing values and features on different scales without extra work, which suits a ranker that mixes model scores, popularity counts and context such as the hour of the day. It also supports ranking objectives directly.

A further advantage of trees is that their decisions can be explained. Lundberg et al. (2020) showed how to compute exact Shapley values for tree models quickly, which gives each feature a share of the credit for a single prediction. Zhang and Chen (2020) surveyed explainable recommendation more broadly. Explanations are not only a technical nicety. Liu and Wang (2025) found in a user study that explanations affect how much people trust a recommender, and Wardatzky et al. (2025) reviewed how the effect of explanations depends on who the user is. Our web app uses this idea in a simpler form. Its "Why this title?" panel shows the clues the ranker saw for a title, with a plain-language hint on whether each clue is high or low for that user. Unlike the method of Lundberg et al. (2020), it does not split the score exactly between the clues (Chapter 4).

## 2.6 Context-Aware and Session-Aware Recommendation

The IBM problem statement asks for "real-time context". In the literature, context means anything about the situation of a recommendation beyond the user and the item, such as time, place, device or company.

Adomavicius et al. (2022) describe three ways to use context. Pre-filtering removes data that does not match the current context before recommending. Post-filtering adjusts the final list afterwards. Contextual modelling puts context directly into the model. We followed the third approach, by giving the ranker context features. Reviews by Raza and Ding (2019) and Kulkarni and Rodd (2020) list many studies that report gains from context. However, they also point out that many of them use small or simulated datasets, and that good context data is hard to get. Yoon and Choi (2023) built a real-time context-aware recommender for tourism, where location and weather clearly matter. Whether context matters as much for watching films at home is less clear.

A related line of work looks at the current session. Quadrana et al. (2018) surveyed sequence-aware recommenders, which use the order of recent actions, and S. Wang et al. (2021) surveyed session-based recommenders. Interestingly, Ludewig et al. (2021) compared neural and simple session-based methods and found that simple nearest-neighbour methods were often as good as the neural ones. More recently, Jannach and Zanker (2024) surveyed intent-aware recommenders, which try to infer what the user wants right now, for example a quick episode or a long film.

All in all, the literature says that context can help, but the size of the gain depends heavily on the domain and the data. This is why we treated context as a question to test (RQ2) rather than a feature to assume.

## 2.7 Multi-Armed Bandits and the Cold-Start Problem

A new release has no viewing history. Hence, a recommender trained on past behaviour cannot know whether people will like it. The platform faces a trade-off: show the new title to learn about it (exploration), or show titles already known to be popular (exploitation).

The multi-armed bandit is the standard framework for this trade-off. Auer et al. (2002) introduced the Upper Confidence Bound algorithm known as UCB1, which picks the option with the highest optimistic estimate of its reward. The optimism shrinks as evidence builds up, so the algorithm explores early and exploits later. Russo et al. (2018) explain the main alternative, Thompson sampling, which picks options in proportion to the chance that each one is the best. Li et al. (2010) applied a contextual bandit to news recommendation at Yahoo! and introduced a way to evaluate bandits offline by replaying logged data. This replay idea is close to how we evaluated our bandit.

Silva et al. (2022) surveyed bandits in recommendation and found them used mainly for cold start, for balancing exploration in live systems, and for choosing among recommendation strategies. Jeunen and Goethals (2021) studied bandits that fill a top-K list and showed how to share exposure more fairly among items. This connects to a result we report later: our best-earning bandit concentrated exposure on a few titles. On the business side, Cao et al. (2024) studied how competition between platforms changes the balance between exploration and exploitation in recommendation algorithms, a reminder that the right amount of exploration is also a strategic choice.

Bandits are one answer to cold start, but not the only one. Feng et al. (2021) proposed a hybrid model for new users, and Glisovic et al. (2025) surveyed methods for new items in e-commerce, most of which rely on content features. Our design combines both answers: the SBERT content lane for new titles in the main list, and a UCB bandit that fills two reserved slots with new releases.

## 2.8 Evaluation Practice and Offline Testing

How a recommender is tested can change the conclusion. Several recent studies warn that common practice inflates results.

**Data splits.** Meng et al. (2020) showed that the way data is split into training and test sets changes which model looks best. Ji et al. (2023) showed that random splits let a model learn from interactions that happened after the moment it is supposed to predict, which they call data leakage. Both papers recommend splitting by time. Hidasi and Czapp (2023) listed further flaws common in offline evaluation, from unsuitable datasets to inconsistent metrics.

**Metrics.** Krichene and Rendle (2020) showed that the popular shortcut of scoring a model against a small random sample of items, instead of the full catalogue, can reverse the ranking of models. Sun et al. (2020) called for standard and transparent evaluation settings so that results can be compared fairly. Beyond accuracy, Kaminskas and Bridge (2016) argued that diversity, novelty and coverage also matter, because an accurate list of the same famous titles is of little use. Chen et al. (2023) surveyed the biases in recommender data and models, including popularity bias, and Rhee et al. (2022) proposed one way to counter it.

**Offline versus online.** The final test of a recommender is its effect on real users. Kohavi et al. (2020) explain how to run trustworthy online controlled experiments (A/B tests). Jannach and Jugovac (2019) reviewed the published evidence on business value and found real gains in clicks, sales and engagement, but also cases where offline improvements did not carry over online. Edizel et al. (2024) reported gaps between offline and online metrics in a streaming setting with both series and movies.

We applied these lessons directly. We split by time, never at random; scored against the full catalogue, not a sample; compared with tuned simple baselines; wrote our predictions down before opening the test data; and kept the test set locked until a single final run (Chapter 3).

## 2.9 Serving Recommendations at Scale

A recommender is only useful if it answers quickly. The candidate stage needs a fast nearest-neighbour search over millions of vectors. Malkov and Yashunin (2020) proposed Hierarchical Navigable Small World (HNSW) graphs, a widely used method for approximate nearest-neighbour search. Johnson et al. (2021) built FAISS for billion-scale similarity search on graphics processors. Wang, Yi, et al. (2021) described Milvus, an open-source database built specially for vectors, which is the system behind the Zilliz Cloud service we used. Pan et al. (2024) surveyed vector database systems and the trade-offs between speed, accuracy and memory.

For the serving layer itself, serverless computing is attractive for workloads that rise and fall during the day. Eismann et al. (2021) examined why and when teams choose serverless designs, and Aslani and Ghobaei-Arani (2025) surveyed machine learning inference on serverless platforms. Both point to the same weakness: a "cold start" delay when a new instance of the function starts up. We measured exactly this delay on AWS Lambda (Chapter 4).

## 2.10 Industry Practice and the OTT Consumer in India

### 2.10.1 What Recommendations Are Worth to a Platform

Gomez-Uribe and Hunt (2015) gave the most cited account of recommendation at Netflix. Recommendations drove about 80% of hours streamed, and the company estimated that personalisation saved it more than US$1 billion a year by reducing cancellations. Steck et al. (2021) added later lessons from the same company.

Recommendations also change how customers value what they see. Adomavicius et al. (2018) found in experiments that a displayed recommendation raised consumers' willingness to pay for a product. Choice overload adds another angle: Chernev et al. (2015) found that a larger choice set can reduce satisfaction and the likelihood of choosing at all, under conditions that fit a streaming catalogue well. For retention, Ascarza (2018) showed that targeting the customers most likely to leave is not always effective, and that the customers who respond most to an intervention are the ones worth targeting. Hence, a recommender's effect on churn has to be measured, not assumed.

### 2.10.2 Why Indian Viewers Subscribe and Stay

Indian studies focus mostly on why people adopt and keep OTT services. Nagaraj et al. (2021) studied the factors behind Indian consumers' willingness to subscribe. Gupta and Singharia (2021) examined OTT consumption during the COVID-19 lockdown, when viewing jumped. Sadana and Sharma (2021) studied how OTT platforms engage young consumers compared with pay television, and Menon (2024) tested which uses and gratifications predict Indian users' affinity, satisfaction and cord-cutting. Camilleri and Falzon (2021), studying viewers outside India, combined the technology acceptance model with uses and gratifications theory to explain streaming use, and T. Wu et al. (2024) reviewed the cognitive factors behind perceived value and subscription intention.

One recent study speaks to recommendations directly. Hong et al. (2026) examined users' dissatisfaction with the recommendation algorithms of video streaming services and how users cope with them. Their findings suggest that poor recommendations are a source of frustration in their own right, not just a missed opportunity.

### 2.10.3 Privacy and Trust

Recommenders run on personal data, so privacy is part of the design. Himeur et al. (2022) and Pramod (2023) reviewed security and privacy-preserving techniques for recommender systems, from data minimisation to federated learning. In India, the Digital Personal Data Protection Act, 2023 sets the legal frame for processing such data (Ministry of Law and Justice, 2023). Jannach et al. (2022) list trust, fairness and responsibility among the main open questions for the field.

## 2.11 Summary of Key Studies

Table 2.1 summarises the studies that most directly shaped our design.

**Table 2.1** Summary of key studies and their use in this project

| Study | Focus | Main finding | Use in this project |
|---|---|---|---|
| Covington et al. (2016) | YouTube recommender | Two stages: fast candidate generation, then detailed ranking | Overall two-stage design |
| Yi et al. (2019) | Two-tower retrieval | In-batch negatives with popularity correction scale to large catalogues | Two-tower training method |
| He et al. (2017) | Neural collaborative filtering | A neural network can model user-item interactions beyond a dot product | NCF score as a ranker input |
| Rendle et al. (2020) | NCF vs matrix factorization | A tuned dot product can beat NCF | Use NCF as a feature, not as the final model |
| Ferrari Dacrema et al. (2021) | Reproducibility | Simple tuned baselines often beat neural methods | Tuned popularity and item-kNN baselines |
| Reimers and Gurevych (2019) | Sentence-BERT | Fast sentence vectors for similarity search | Content lane from TMDB descriptions |
| Chen and Guestrin (2016) | XGBoost | Scalable gradient-boosted trees | Ranking model |
| Lundberg et al. (2020) | Tree explanations | Exact feature attributions for tree models | Idea behind the "Why this title?" panel; exact attributions left for future work |
| Adomavicius et al. (2022) | Context-aware recommendation | Three ways to use context; contextual modelling | Context features in the ranker |
| Auer et al. (2002) | UCB1 bandit | Optimism in the face of uncertainty | New-release bandit |
| Li et al. (2010) | Contextual bandit at Yahoo! | Offline replay evaluation of bandits | Replay simulation of the bandit |
| Ji et al. (2023) | Data leakage | Random splits leak future data | Time-based splits only |
| Krichene and Rendle (2020) | Sampled metrics | Sampled metrics can mislead | Full-catalogue evaluation |
| Kohavi et al. (2020) | A/B testing | Online controlled experiments decide | Proposed A/B test before rollout |
| Gomez-Uribe and Hunt (2015) | Netflix business value | Recommendations reduce churn and drive viewing | Business case in Chapter 1 |
| Hong et al. (2026) | Streaming users | Poor recommendations cause dissatisfaction | Motivation for explainability |

*Source: Compiled by the authors.*

## 2.12 Research Gap

The literature is large, but four gaps stand out for an Indian OTT platform. Table 2.2 lists them with our response.

**Table 2.2** Research gaps and how this project responds

| Gap in the literature | Evidence | How this project responds |
|---|---|---|
| Methods are usually studied one at a time. Few studies combine retrieval, ranking, a bandit for new titles and serving in one system and test it end to end | Surveys cover each stage separately (Zhang et al., 2019; Silva et al., 2022; Adomavicius et al., 2022) | A single pipeline with all four stages, evaluated end to end and deployed |
| Many reported gains come from flawed or optimistic evaluation | Ferrari Dacrema et al. (2021); Ji et al. (2023); Hidasi and Czapp (2023) | Time-based splits, full-catalogue metrics, tuned baselines, and predictions written down before a single locked test |
| The value of real-time context for home viewing is unclear | Reviews report mixed gains, often on small or simulated data (Raza & Ding, 2019; Kulkarni & Rodd, 2020) | Context is tested as a research question, with its size measured, and simulated data clearly labelled |
| Indian OTT research focuses on adoption and satisfaction, rarely on the recommender itself or its cost | Nagaraj et al. (2021); Menon (2024); Sadana and Sharma (2021) | A working recommender with measured latency and cost, linked to an ROI model for an Indian platform |

*Source: Prepared by the authors.*

In short, the gap is practical. The building blocks are well known, but there are few open, honest, end-to-end examples that show what they deliver together, what they cost to run, and what that means in rupees for an Indian service. This project tries to fill that gap.

## 2.13 Conceptual Framework

Figure 2.1 shows the conceptual framework that links the literature to our research questions.

![Figure 2.1 Conceptual framework: from data inputs through the recommender stages to measured outcomes and business KPIs](../figures/fig2_1_conceptual_framework.png)

*Source: Prepared by the authors.*

The framework reads from left to right. Four kinds of input (user history, title content, context and new releases) feed four parts of the recommender. Each part is tied to a research question. The parts produce outcomes we can measure offline: ranking quality, catalogue reach, likes on new releases, and response time and cost. These outcomes in turn connect to business KPIs.

Most links in the framework can be measured with our data. The dashed links into retention cannot. The literature suggests they exist (Gomez-Uribe & Hunt, 2015), but it also warns that offline gains do not always appear online (Jannach & Jugovac, 2019). Hence, the framework includes moderating factors along the bottom: the offline-to-online gap, popularity bias, cold start and data privacy. These factors return in Chapter 5, where we discuss what a real rollout would require.
