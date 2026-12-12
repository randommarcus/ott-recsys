# Chapter 3: Data and Methodology

## 3.1 Research Design

This is an applied, quantitative study built around one artefact: a working recommender system. We did not survey users or run interviews. Instead, we built the system, tested it on historical data under strict rules, and then put it on the cloud to measure speed and cost.

The design follows three principles taken from the literature in Chapter 2:

1. **Train on the past, test on the future.** Data is always split by time, never at random (Ji et al., 2023; Meng et al., 2020).
2. **Beat the simple options first.** Every model is compared with popularity and item-based nearest neighbours, tuned properly (Ferrari Dacrema et al., 2021).
3. **Write the prediction down before looking.** Before each major experiment, we committed our expected result to the project's Git history. The final test data stayed locked until a single, pre-planned run.

The research questions from Chapter 1 map onto the work as follows. RQ1 (does the two-stage design beat simple baselines?) is answered by the candidate generation and ranking stages. RQ2 (does real-time context help?) is answered by a ladder of rankers that differ only in their context features. RQ3 (can a bandit surface new releases at an acceptable cost?) is answered by a simulation of the new-release shelf, together with latency and cost measurements on AWS.

## 3.2 Data Sources

No Indian OTT platform publishes its viewing logs, so we needed public data that behaves like viewing data and is widely used in research, so that our results can be compared with published work. We used two sources.

**MovieLens 25M.** This is a collection of 25 million movie ratings gathered by the GroupLens research lab at the University of Minnesota (GroupLens Research, n.d.; Harper & Konstan, 2015). It covers about 162,000 users and 62,000 movies between 1995 and 2019. Each rating is on a scale of 0.5 to 5 stars and comes with a timestamp. The release also contains movie titles, genres, user tags and a link file that maps each movie to its ID on other sites.

**The Movie Database (TMDB).** TMDB is a community-built movie database with a public API (The Movie Database, n.d.). Through the MovieLens link file, we fetched the plot description and release date of each movie. Ratings say nothing about a movie that nobody has rated yet, which is the position of every new release on an OTT platform, so the descriptions give the system something to work with. This product uses the TMDB API but is not endorsed or certified by TMDB.

Apart from these two, the project uses one **simulated** variable: the viewer's device. MovieLens does not record devices, but the IBM problem statement asks for device as a context feature. Every device value in this report is simulated, and we label it as such wherever it appears.

## 3.3 Sample and Data Dictionary

### 3.3.1 Drawing the Sample

The full MovieLens 25M set is too large to train several deep models on a laptop with 16 GB of RAM, so we drew a random sample of 20,000 users, using a fixed random seed (42) so that anyone can draw the same sample again. Only users with at least 20 ratings were eligible, and every rating of each chosen user was kept. Table 3.1 describes the sample.

**Table 3.1** Profile of the 20,000-user sample

| Measure | Value |
|---|---|
| Users | 20,000 |
| Ratings | 3,101,914 |
| Movies with at least one rating | 33,392 |
| Period | 29 January 1996 to 21 November 2019 |
| Sparsity (empty cells in the user-by-movie grid) | 99.5% |
| Ratings per user | median 72, mean 155, maximum 8,913 |
| Ratings per movie | median 4, mean 93; 9,997 movies have exactly one rating |
| Share of ratings of 4 stars or more | 49.9% |
| Duplicates and missing ratings | none |
| Movies without a TMDB ID | 48 |
| Movies without a genre | 1,081 |

*Source: Computed by the authors from MovieLens 25M.*

### 3.3.2 Data Dictionary

After cleaning, the data sits in four tables. Table 3.2 lists their fields. The derived fields (marked "derived") were computed by us; the rest come straight from the sources.

**Table 3.2** Data dictionary

| Table | Field | Type | Description |
|---|---|---|---|
| Interactions | user_id | integer | Anonymous MovieLens user number |
| Interactions | item_id | integer | MovieLens movie number |
| Interactions | rating | decimal | Star rating, 0.5 to 5 in steps of 0.5 |
| Interactions | timestamp, ts | integer, date-time | When the rating was given (UTC) |
| Interactions | label | 0 or 1 | Derived: 1 if the rating is 4 stars or more (a "like") |
| Interactions | session_id | integer | Derived: a new session starts after 30 minutes without a rating |
| Interactions | pos_in_session, session_len_so_far | integer | Derived: position of the rating inside its session |
| Interactions | in_burst | true or false | Derived: part of 30 or more ratings inside 10 minutes |
| Interactions | hour, dow | integer | Derived: hour of day (UTC) and day of week (0 = Monday) |
| Movies | movieId, title | integer, text | Movie number and title with release year, for example "Toy Story (1995)" |
| Movies | genres | text | One or more of 19 genres, separated by "\|" |
| Links | imdbId, tmdbId | text, integer | IDs on IMDb and TMDB |
| Item texts | text | text | Derived: title, genres and TMDB plot description joined into one passage |
| Item texts | source | text | "overview" if a TMDB description was found, otherwise "fallback" |
| Context (simulated) | device | category | SIMULATED: TV, mobile, tablet or web; not present in MovieLens |

*Source: Prepared by the authors.*

## 3.4 Data Preparation

We kept the preparation steps short and reproducible. Each step is a script in the project repository, so the whole chain can be re-run from the raw files.

1. **Load and sample.** Read the MovieLens files, keep the 20,000 sampled users, and check for duplicates and missing values (none were found).
2. **Label.** Turn each rating into a like (4 stars or more) or a non-like. This splits the data almost exactly in half. A 2-star rating still means the person watched the movie, so a non-like means "watched but not enjoyed" and says nothing about titles the person skipped.
3. **Sessions.** Sort each user's ratings by time and start a new session after 30 minutes of silence. Flag ratings that sit in bursts of 30 or more inside 10 minutes.
4. **Time features.** Extract hour of day and day of week. Timestamps are in UTC and the users' locations are unknown, so the hour is not local time.
5. **Content text.** Fetch TMDB details for all 33,319 linked TMDB IDs. 32,859 requests succeeded and 440 IDs no longer existed on TMDB. 32,873 movies (98.4%) ended up with a usable description; for the remaining 519 we used the title, genres and MovieLens tags instead.
6. **Embeddings.** Turn each movie's text into a 384-number vector with the all-MiniLM-L6-v2 Sentence-BERT model (Hugging Face, n.d.; SBERT.net, n.d.). We then subtracted the average vector of all movies from each one (centring), because raw sentence vectors share a large common direction that makes every movie look alike.
7. **Split.** Divide the data by time into training, validation and test parts (Section 3.7).

## 3.5 Exploratory Data Analysis

We studied the data before building anything. To keep this analysis from shaping any modelling choice unfairly, the charts in this section use only the development portion of the data: the 2,636,627 ratings given up to 28 March 2017 (85% of the sample). The final test period was never opened for this purpose.

### 3.5.1 Activity Over Time

Chart 3.1 shows how many ratings were given each year.

![Chart 3.1 Ratings per year in the development data](../figures/chart3_1_ratings_per_year.png)

*Source: Computed by the authors from MovieLens 25M.*

Activity is uneven. There are peaks in 1996, 2000, 2005 and 2015 to 2016, and a low point in 1998. The peaks match periods when the MovieLens website gained many new members, so the data reflects the history of one website as much as the habits of its viewers.

**Business insight.** A platform's own data has the same problem. Marketing pushes, big launches and app redesigns change who shows up and how much they do. A recommender trained on one period may face a different audience in the next. We split by time mainly for this reason (Section 3.7), because a time split tests the system under this kind of change.

### 3.5.2 How People Rate

![Chart 3.2 Distribution of star ratings](../figures/chart3_2_rating_distribution.png)

*Source: Computed by the authors from MovieLens 25M.*

Chart 3.2 shows that 4 stars is the most common rating, followed by 3 stars. The average rating is 3.53. Whole-star ratings are far more common than half-stars. When we draw the like line at 4 stars, 49.9% of the ratings count as likes, which gives the models a balanced target.

**Business insight.** Viewers tend to rate generously, so a simple average rating says little; the useful signal is how a title compares with others the same person has seen. This supports a ranking approach (which title should come first for this person?) over predicting the exact star rating.

### 3.5.3 The Long Tail of the Catalogue

Chart 3.3 shows how unevenly ratings spread across the catalogue.

![Chart 3.3 Concentration of ratings across the catalogue](../figures/chart3_3_long_tail.png)

*Source: Computed by the authors from MovieLens 25M.*

The top 1% of movies collect 30% of all ratings. The top 10% collect 83%, and the top 20% collect 93%. At the other end, the bottom half of the catalogue gets less than 1% of ratings. 12,149 movies have five ratings or fewer, and 5,868 have exactly one. Likes are just as concentrated: the 100 most-liked movies account for 23% of all likes.

**Business insight.** This is the long tail that Fleder and Hosanagar (2009) warned about. An OTT platform pays for its whole catalogue, but most titles are almost never watched. A recommender that only pushes the popular titles will score well on paper and still leave most of the catalogue idle. For this reason, we measure catalogue coverage alongside accuracy (Chapter 4), and we built a content lane that can reach titles with few or no ratings.

### 3.5.4 Light and Heavy Users

![Chart 3.4 Number of ratings per user](../figures/chart3_4_ratings_per_user.png)

*Source: Computed by the authors from MovieLens 25M.*

Chart 3.4 uses a log scale, because the spread is huge. The median user gave 69 ratings in the development period, but the top 10% of users gave 46% of all ratings, and one user gave 7,488. Tastes differ widely too: one user in ten likes fewer than 29% of the movies they rate, while another one in ten likes more than 81%.

**Business insight.** If a model treats every rating equally, a few heavy users dominate what it learns. We report results averaged over users, not over ratings, so that each subscriber counts once, in the way a platform counts its customers.

### 3.5.5 Genres

![Chart 3.5 Ratings and like rate by genre](../figures/chart3_5_genres.png)

*Source: Computed by the authors from MovieLens 25M. A movie counts once in each of its genres.*

Drama, comedy and action get the most ratings (Chart 3.5). However, volume and satisfaction do not move together. Comedy and horror are rated a lot but liked less often than average (45% and 41%). War films, documentaries and film noir are rated less often, but liked far more often (61%, 58% and 69%).

**Business insight.** Some genres draw large audiences that are often disappointed, while others serve smaller audiences that are usually satisfied. A popularity-driven home screen will push the first group, whereas a personalised one can match the second group to the right people, which is why genre affinity is one of the ranker's inputs.

### 3.5.6 Time of Day and Day of Week

![Chart 3.6 Rating activity by hour of day (UTC) and by day of week](../figures/chart3_6_time_of_day.png)

*Source: Computed by the authors from MovieLens 25M.*

Activity peaks between 19:00 and 22:00 UTC, which fits an American evening, and is lowest around 09:00 UTC (Chart 3.6). Monday and Sunday are the busiest days. However, the orange line shows that the share of likes hardly changes through the day: it stays between about 47% and 52%.

**Business insight.** Time of day changes how many people show up, but in this data it barely changes what they like. We therefore expected the time features to add only a little to ranking quality, and we wrote that expectation down before testing it (Chapter 4). On a real platform, where the hour is local and the device is known, the effect could be larger.

### 3.5.7 Sessions

![Chart 3.7 Session length: share of sessions and share of ratings](../figures/chart3_7_session_length.png)

*Source: Computed by the authors from MovieLens 25M.*

Most sessions are short: 46% contain a single rating, and the median session has two. Yet most ratings come from long sessions. Sessions of 20 or more ratings hold 86% of all ratings, and 58% of all ratings sit in bursts of 30 or more within ten minutes (Chart 3.7).

**Business insight.** Nobody watches 30 films in ten minutes, so these bursts are people rating old favourites in one sitting. Our "session" features therefore describe rating sprees, and we treat any gain from them with caution. A real OTT log, with play starts and watch time, would give much better session signals.

### 3.5.8 New Titles Versus the Back Catalogue

![Chart 3.8 Age of a movie when it was rated, with like rate](../figures/chart3_8_movie_age.png)

*Source: Computed by the authors from MovieLens 25M. Release year taken from the movie title.*

Only 13% of ratings are for movies released in the same or the previous year (Chart 3.8). The median movie was nine years old when it was rated. Older classics (21 years or more) are liked most often, at 58%, probably because only well-regarded old films are still being watched decades later.

**Business insight.** New releases get a small share of attention even though they cost the most to acquire. A recommender trained on past behaviour leans towards the proven back catalogue. A reserved new-release shelf with its own selection logic (our multi-armed bandit) is meant to correct this.

### 3.5.9 Summary of Findings

**Table 3.3** Key findings from the exploratory analysis and their effect on the design

| Finding | Effect on the design |
|---|---|
| Activity changes sharply over time | Split by time, never at random |
| Half the ratings are likes; ratings are generous | Predict likes and rank titles, not exact stars |
| 10% of movies take 83% of ratings | Measure coverage; add a content lane for rarely rated titles |
| 10% of users give 46% of ratings | Average results over users |
| Genres differ in how often they satisfy | Genre affinity as a ranker input |
| Like rate barely changes by hour | Expect a small gain from time context; test it |
| Sessions are rating sprees | Treat session features with caution |
| New releases get 13% of attention | Reserved new-release shelf with a bandit |

*Source: Prepared by the authors.*

## 3.6 Limitations of the Data

The analysis above revealed four limits that shape what this report can claim.

- **Ratings are not views.** MovieLens records ratings on a website instead of plays on a streaming service, so we predict what a user will like and cannot predict what they will click or how long they will watch.
- **No device data.** Device is simulated. Any device effect in this report is a demonstration that the pipeline can learn one, not a finding.
- **UTC time only.** The hour of day is not the viewer's local hour.
- **Enthusiast users.** People who rate dozens of films on a research website are not a random sample of Indian OTT subscribers. The data is a reasonable proxy for taste but does not describe any real Indian audience.

## 3.7 Splitting the Data and Locking the Test Set

### 3.7.1 Two Time-Based Splits

We used two splits, each for a different question (Figure 3.1).

![Figure 3.1 The two time-based splits: one calendar cutoff for new releases, and a per-user split for personalisation](../figures/fig3_1_splits.png)

*Source: Prepared by the authors.*

**The calendar split** puts one cutoff date on everyone: training up to 3 February 2015, validation up to 28 March 2017, and testing up to 21 November 2019. It answers the question "how well does the system handle movies released after the cutoff?", so we used it for the new-release lane and the bandit. However, it is a poor test of personalisation. Many MovieLens users rate their whole history in one go and then leave, so 2,610 of the 2,986 users in the test period had never appeared in training. A system cannot personalise for someone it has never seen.

**The per-user split** solves this. For each user, we sorted their ratings by time and kept the oldest 70% for training, the next 10% for validation and the newest 20% for testing. Every user appears in all three parts, and the model always predicts a user's future from that user's own past. Table 3.4 shows the sizes.

**Table 3.4** The per-user time split

| Part | Ratings | Used for |
|---|---|---|
| Training (oldest 70% of each user) | 2,187,571 | Fitting every model |
| Validation (next 10%) | 301,690 | Tuning, model choice and training the ranker; 18,530 users have at least one like |
| Test (newest 20%) | 612,653 | One final measurement; 19,530 users have at least one like |

*Source: Computed by the authors.*

### 3.7.2 Locking the Test Set

Looking at the test data while making decisions inflates results, so we made the test data impossible to read during development. Any code that tried to read the test portion raised an error, automated tests scanned all tuning code for references to it, and every tuning script was run once with test reads made fatal.

The final evaluation plan, with five pre-registered predictions (P1 to P5), was committed before the lock was opened. The lock was opened exactly once, on 26 October 2026, by a script that refuses to run a second time. All headline results in Chapter 4 come from that single run.

## 3.8 System Architecture

The system has an offline part and an online part (Figure 3.2). All training happens offline on a laptop, where TensorFlow is allowed. The online part on AWS only loads numbers that were computed in advance and does light arithmetic, so it does not need TensorFlow at all.

![Figure 3.2 System architecture: offline training on the laptop and online serving on AWS](../figures/fig3_2_architecture.png)

*Source: Prepared by the authors.*

A request passes through a funnel (Figure 3.3). Candidate generation narrows 33,392 movies down to 230. The ranker orders those 230 and keeps the best 18. A bandit then fills two reserved slots with new releases, so the user sees 20 titles.

![Figure 3.3 From the full catalogue to the 20 titles a user sees](../figures/fig3_3_funnel.png)

*Source: Prepared by the authors.*

## 3.9 Models

### 3.9.1 Candidate Generation: Two-Tower Model and Content Lane

**Two-tower model.** We built it in TensorFlow and Keras (Keras Team, n.d.; TensorFlow, n.d.), as the project guide required. The movie tower turns each movie into a 64-number vector. The user tower takes the vectors of the user's last 20 liked movies, averages them and passes the average through one dense layer. The model therefore keeps no separate ID for each user, and a user's vector can be updated the moment they like something new, without retraining.

The model was trained on 1.09 million pairs of (recent history, next liked movie). In each batch of 2,048 pairs, it learns to score each user's real next like above the movies liked by the other users in the batch. Popular movies appear in many batches, so they get pushed down unfairly. We corrected this with the log-popularity adjustment of Yi et al. (2019). We tried three versions: movie ID only, description only, and both. The ID-only version was best on validation for movies that already had ratings, so it fills the main 200 candidate slots.

**Content lane.** An ID-only model cannot recommend a movie with no ratings, because that movie has no learned vector. To fill this gap, a user's taste profile is the average of the centred SBERT vectors of the movies they liked. New movies are scored by how close their description vector is to that profile. The search runs in a vector database (Milvus or Zilliz Cloud) among movies with no likes in the training data, and its best 30 results are added after the main 200. Any candidate released after the time of the request is removed.

### 3.9.2 Ranking: NCF and XGBoost

**NCF.** We built the NeuMF version of Neural Collaborative Filtering (He et al., 2017) in TensorFlow. It learns two 32-number vectors per user and per movie and passes them through hidden layers of 64, 32 and 16 units. It was trained with four sampled non-liked movies for each liked one. Following Rendle et al. (2020), we did not use NCF as a recommender on its own. Its score is one input to the ranker. For the final test, NCF's user vectors were refreshed with each user's validation likes, while the rest of the network stayed frozen.

**XGBoost ranker.** The ranker is a gradient-boosted tree model (Chen & Guestrin, 2016) trained with the ranking objective "rank:ndcg" (XGBoost Developers, n.d.). It learns from pairs of candidates for the same user, one liked and one not, and gives extra weight to mistakes near the top of the list. Table 3.5 lists its inputs.

**Table 3.5** Inputs of the XGBoost ranker

| Group | Inputs | Count |
|---|---|---|
| Two-tower | Similarity score; position in the two-tower list | 2 |
| NCF | Predicted like score; whether NCF knows this user; whether it knows this movie | 3 |
| Popularity | Number of likes the movie had before the request | 1 |
| Content | Description similarity to the user's profile; genre match with the user's favourite genres | 2 |
| Movie | Age in days at the request; whether it came from the content lane; 19 genre flags | 21 |
| Time context (M1 and above) | Hour of day and day of week (UTC) | 2 |
| Session context (M2 and above) | Minutes since last activity; whether mid-session; session length so far; like rate in the session; genre and content match with the session | 6 |
| Device (M3 only) | SIMULATED device, four categories | 4 |

*Source: Prepared by the authors.*

Every input is computed only from data before the request time. Automated tests check this by adding future ratings and confirming that no input changes.

The ranker learns from the validation period. Each of the 18,530 validation users' 230 candidates became a row, labelled 1 if the user liked the movie in that period. This gave 3.93 million rows, of which 1.82% were likes. The two-tower and NCF scores in these rows came from models that had never seen the validation period, so the ranker learned from honest scores.

### 3.9.3 The Context Ladder

To measure what each kind of context is worth (RQ2), we trained rankers that differ only in their inputs:

- **M0:** no context (29 inputs).
- **M1:** M0 plus hour and day of week (31 inputs).
- **M2:** M1 plus session features (37 inputs). This is the main model.
- **M3a:** M2 plus a SIMULATED device that is random. It should add nothing, so it works as a check.
- **M3b:** M2 plus a SIMULATED device with a planted effect: on simulated mobile requests, 60% of the likes for dramas without comedy were removed from the training labels. The model should pick this up, and the same model with device values shuffled should not. This is a pipeline demonstration, not a finding.

### 3.9.4 New Releases: The UCB Bandit

The new-release shelf uses the Upper Confidence Bound algorithm (Auer et al., 2002). For each new title, it adds a bonus to the observed like rate. The fewer times a title has been shown, the bigger the bonus, so a title is shown if it is either good or still uncertain:

[[EQ 3.1]] score(title) = like rate(title) + c × √( ln(total shows) / shows(title) )

The constant c sets how much the bandit explores. The textbook value explored far too much with hundreds of titles, so we tuned c on the first half of the validation requests and confirmed it on the second half with fresh random seeds. The chosen value was c = 0.2. We compared UCB with Thompson sampling (Russo et al., 2018), epsilon-greedy, greedy and random selection.

Testing a bandit properly needs live users. The replay method of Li et al. (2010) needs logs where titles were shown at random, which MovieLens does not have. We therefore evaluated the bandit with a simulation built from real data: the arms are movies released shortly before or during the evaluation window and never rated before it (the main set has 629 movies with at least five ratings in the window); each movie's hidden like rate comes from its real ratings, pulled towards the overall average; requests are real session starts; each request has two reserved slots; and each setting is run 30 times. Every bandit number in this report is labelled SIMULATION, NOT AN A/B TEST.

### 3.9.5 Serving on AWS

The online part runs on AWS Lambda with DynamoDB (Amazon Web Services, n.d.-b, n.d.-e), in the Frankfurt region. Lambda limits a zipped upload to 50 MiB, which TensorFlow and XGBoost cannot fit into, so we rewrote the scoring in plain NumPy (Harris et al., 2020): the user vectors, the NCF score and a small evaluator that walks the XGBoost trees. On 200,000 real rows, it matched XGBoost's own predictions to within 0.0001. The final package is 49.4 MiB.

A request goes through five steps: a signed request arrives; the user's record is read from DynamoDB; the 37 inputs are computed and scored; 18 slots are filled by rank and two by the bandit; and the 20 titles are returned with timings. In precomputed mode, the candidates come from DynamoDB. In live mode, they are built fresh with two searches in Zilliz Cloud (Zilliz, n.d.), the hosted version of Milvus (Milvus, n.d.-a; Wang, Yi, et al., 2021). The Zilliz key is stored encrypted in AWS Systems Manager (Amazon Web Services, n.d.-g), access is limited through IAM (Amazon Web Services, n.d.-d), and logs are kept for seven days in CloudWatch (Amazon Web Services, n.d.-a). Prices were taken from the official AWS pricing pages (Amazon Web Services, n.d.-c, n.d.-f).

## 3.10 Evaluation Metrics and Baselines

**Recall@K.** Of all the movies a user went on to like, what share appeared in the top K? Recall@200 judges candidate generation, and Recall@20 judges the final screen.

**NDCG@10.** NDCG looks at the top 10 and gives more credit for a liked movie near the top (Järvelin & Kekäläinen, 2002):

[[EQ 3.2]] DCG@10 = Σ (i = 1 to 10) rel(i) / log2(i + 1),   NDCG@10 = DCG@10 / ideal DCG@10

where rel(i) is 1 if the movie at position i was liked and 0 otherwise, and the ideal DCG is the best score possible for that user. NDCG@10 is our main ranking measure, and it is averaged over users.

**Coverage.** The number of different movies recommended across all users. A system that shows everyone the same hits has low coverage.

**End-to-end scoring.** A ranker can only reorder what candidate generation gives it. For that reason, our main numbers count every liked movie, including ones that never reached the 230 candidates. All metrics are computed over the full catalogue, not a small sample of it (Krichene & Rendle, 2020).

**Baselines.** Random order; popularity (most-liked movies first); and item-based k-nearest neighbours (Sarwar et al., 2001), which recommends movies similar to those a user liked. Each baseline was tuned on validation data, just like our models.

**Uncertainty.** Each difference between two methods comes with a 95% interval from a paired bootstrap over users: we resampled the users many times and checked how much the difference moved. If the interval does not include zero, the difference is unlikely to be luck.

**Speed and cost.** Latency was measured on warm Lambda requests and reported as the median, along with the 95th percentile. Cost per million requests was computed from measured memory and run time and the published AWS prices.

## 3.11 Tools and Software

Table 3.6 lists the main tools. Their documentation, cited throughout this chapter, was our main guide while building.

**Table 3.6** Main software and services

| Purpose | Tool (version) |
|---|---|
| Language | Python 3.12 (Python Software Foundation, n.d.) |
| Deep learning (two-tower, NCF) | TensorFlow 2.20 and Keras 3.15 (TensorFlow, n.d.; Keras Team, n.d.) |
| Text embeddings | Sentence Transformers 6.2, all-MiniLM-L6-v2 (SBERT.net, n.d.; Hugging Face, n.d.) |
| Ranking | XGBoost 3.4 (XGBoost Developers, n.d.) |
| Data handling | pandas 3.1, NumPy 2.5 (pandas development team, n.d.; McKinney, 2010; Harris et al., 2020) |
| Statistics and utilities | SciPy and scikit-learn (Virtanen et al., 2020; Pedregosa et al., 2011) |
| Charts | Matplotlib (Hunter, 2007) |
| Vector database | Milvus via PyMilvus, Zilliz Cloud (Milvus, n.d.-a, n.d.-b; Zilliz, n.d.) |
| Serving | AWS Lambda, DynamoDB, Systems Manager, CloudWatch, IAM; boto3 1.43 (Amazon Web Services, n.d.-a to n.d.-h) |
| Testing | pytest 9.1 (pytest-dev, n.d.), 397 automated tests |
| Report | python-docx 1.2 (python-docx, n.d.) |
| Data | MovieLens 25M, TMDB API (GroupLens Research, n.d.; The Movie Database, n.d.) |

*Source: Prepared by the authors.*

All heavy runs were done on a laptop (WSL2, 16 GB RAM, no graphics card). Every step is a committed script with fixed random seeds. We also used Claude Code, an AI coding assistant, during development, under our direction and review.

## 3.12 Ethical Considerations

**Data consent and licence.** MovieLens was collected by GroupLens from users of its research website and is released for research use. TMDB data was used under its API terms, with the required notice. We did not collect any data from people ourselves.

**Privacy.** The data contains no names, emails or locations, only anonymous user numbers. We did not try to link users to other datasets. For a real Indian platform, the Digital Personal Data Protection Act, 2023 would apply (Ministry of Law and Justice, 2023). Viewing history is personal data, so a rollout would need clear consent, a stated purpose, and a way for subscribers to see and erase their history.

**Honesty about simulated parts.** The device and the bandit's rewards are simulated, and we label them each time. Predictions were written down before results, and misses are reported alongside hits.

**Security.** No password, key or account number is stored in the code or the report. The cloud key lived only in an encrypted AWS parameter, and all cloud resources were deleted after the measurements.

**Fairness and filter bubbles.** A recommender can narrow what people see (Chen et al., 2023). We measure catalogue coverage and the concentration of the bandit's exposure, and we discuss the risk in Chapter 5.
