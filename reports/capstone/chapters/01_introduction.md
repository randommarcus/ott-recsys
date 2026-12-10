# Chapter 1: Introduction and Business Case

## 1.1 Indian OTT Industry Context

Indians now watch more video on phones and smart TVs than ever before. As per the FICCI-EY Media and Entertainment report released in March 2026, digital media crossed ₹1,00,000 crore in 2025 and became the largest segment of the ₹2,78,000 crore Indian media and entertainment industry, overtaking television for the first time (FICCI & EY, 2026). In the same year, 143 million households paid for 216 million video OTT subscriptions, and video subscription revenue grew 61% to reach ₹148 billion.

The audience is far bigger than the paying base. Ormax Media puts India's OTT audience at 601.2 million people in 2025, which is 41.1% of the population (e4m Staff, 2025a). Of these, active paid subscriptions stood at 148.2 million, including those that come through telecom bundles and aggregators. Interestingly, the same report found that the number of people streaming on a connected TV grew 87% in one year to 129.2 million. In other words, India is no longer only a phone-first market. Long-form viewing on the big screen is growing too.

However, growth is slowing. Ormax recorded 10% audience growth in 2025, down from 13% to 14% in the two years before (e4m Staff, 2025a). FICCI and EY (2026) also note that around 71% of subscriptions were bundled with telecom, e-commerce or aggregator plans. This matters for a platform. A subscriber who got the app free with a phone plan has not chosen it, so the platform has to earn every hour of viewing after sign-up.

Table 1.1 gives a snapshot of the leading players. The numbers come from different sources and periods, so they show scale rather than an exact ranking.

**Table 1.1** Leading OTT platforms in India: latest reported figures

| Platform | Owner | Latest reported figure | Source |
|---|---|---|---|
| JioHotstar | JioStar (Reliance and Disney joint venture) | 280 million paying subscribers in May 2025; standalone OTT revenue estimated at about ₹9,500 crore for FY26 | Business Standard (2025); Gupta (2025) |
| Netflix | Netflix Entertainment Services India LLP | Revenue of ₹3,768.98 crore in FY25, up 32.4% from ₹2,845.77 crore; profit after tax ₹84.80 crore | Team Pitch (2025) |
| Prime Video | Amazon | Not reported separately; part of the Amazon Prime membership | Not applicable |
| ZEE5 | Zee Entertainment Enterprises | Revenue of ₹976 crore in FY25, up 6%; EBITDA loss cut to ₹548 crore from ₹1,114 crore | e4m Staff (2025b) |
| SonyLIV | Culver Max Entertainment (Sony Pictures Networks India) | About ₹1,100 to ₹1,200 crore of revenue expected in FY26; parent revenue ₹6,151 crore in FY25 | Gupta (2025); Storyboard18 (2025) |
| Sun NXT | Sun TV Network | About ₹675 crore a year (estimated at 15% of group revenue) | Gupta (2025) |

*Source: Compiled by the authors from the sources listed. FY = Indian financial year ending 31 March.*

Two things stand out in this table. First, the market is crowded. A household that already pays for two services thinks twice before keeping a third. Second, apart from Netflix, most platforms are still chasing profits. ZEE5 halved its loss in FY25, but a loss of ₹548 crore is still a loss (e4m Staff, 2025b). Gupta (2025) adds that most broadcaster-owned OTT platforms continue to operate at a loss, with sports rights adding to the burn. Hence, any lever that keeps subscribers paying for longer without adding much cost deserves attention. Recommendations are one such lever.

## 1.2 The Business Problem: Too Many Titles, Too Little Attention

A large OTT library is both an asset and a problem. ZEE5 alone reports over 1.35 lakh hours of content, with more than 4,000 films and 1,800 TV shows in 12 Indian languages (e4m Staff, 2025b). Nobody can browse a catalogue like that. A viewer opens the app, looks at the first screen, and either finds something or leaves.

Research on consumer choice explains why this matters. A meta-analysis by Chernev et al. (2015) found that a larger set of options can lower satisfaction and the chance of choosing anything at all, especially when people lack clear preferences or the options are hard to compare. On a streaming app, that shows up as endless scrolling followed by closing the app.

Netflix has described the business side of this problem openly. Gomez-Uribe and Hunt (2015) reported that a member typically loses interest after 60 to 90 seconds of browsing, having looked at 10 to 20 titles. They also reported that recommendations drive about 80% of the hours streamed on Netflix, and estimated that personalisation and recommendations together save the company more than US$1 billion a year by reducing cancellations.

Indian platforms face the same problem with a few extra twists:

- **Many languages.** A viewer in Tamil Nadu and a viewer in Punjab may share a phone plan bundle but not a single favourite show.
- **New releases every week.** Platforms spend heavily on originals and film rights. A new title with no viewing history is hard for a typical recommender to place, which is called the cold-start problem.
- **Changing context.** The same person may watch a short episode on the phone during the commute and a film on the TV at night. With connected TV viewing growing 87% in a year (e4m Staff, 2025a), the device and time of day could matter more than before.

The problem statement given to us by IBM asks for an "AI-driven hyper-personalized recommendation engine with real-time context". Simply put, the goal is to show each viewer, at each visit, the few titles that person is most likely to enjoy, while also giving new releases a fair chance to be seen.

Unfortunately, we had no access to the private viewing logs of any Indian platform. Hence, we built and tested the engine on MovieLens 25M, a public dataset of 25 million movie ratings from the GroupLens research lab (Harper & Konstan, 2015), with movie descriptions from The Movie Database (The Movie Database, n.d.). We used a sample of 20,000 users, holding 3,101,914 ratings on 33,392 movies. Chapter 3 explains this choice and its limits in detail.

## 1.3 Research Questions

We framed three research questions. Each one maps to a part of the problem statement and to a business decision a platform would have to take.

1. **RQ1. Accuracy.** Does a two-stage recommender, which first finds candidates with a two-tower neural network and Sentence-BERT text embeddings and then orders them with an XGBoost ranker fed by a Neural Collaborative Filtering (NCF) score, recommend titles that users go on to like more often than simpler methods, when tested on later data?
2. **RQ2. Context.** Does real-time context (hour of the day, day of the week, session length and a simulated device) add measurable accuracy over a ranker that knows only the user's history?
3. **RQ3. New releases and serving.** Can a UCB multi-armed bandit promote new releases at an acceptable cost to relevance, and can the full system answer requests in an interactive time at a low cost per request?

RQ1 asks whether the engine is worth building at all. RQ2 asks whether the "real-time context" part of the brief earns its place. RQ3 asks whether the engine can serve the business goals around new content and run cheaply in production.

## 1.4 Objectives

To answer these questions, we set seven objectives:

1. Build a candidate generation stage that combines a two-tower model (TensorFlow) with Sentence-BERT embeddings of movie descriptions stored in a Milvus vector database.
2. Build a ranking stage that uses an XGBoost ranker with an NCF score and context features.
3. Build a UCB bandit that fills reserved slots on the home screen with new releases.
4. Evaluate every stage against simple baselines on a time-based split, with predictions written down before the final test, so that the results cannot be tuned after the fact.
5. Deploy the system on AWS Lambda with DynamoDB and measure its response time and running cost.
6. Translate the measured results into a business case for an Indian OTT platform.
7. Build a demonstration web app that shows the recommendations live and explains why each title was picked.

## 1.5 Key Performance Indicators

A recommender cannot be judged by one number. A platform cares about viewing, retention and cost, whereas a data scientist measures ranking quality offline. Table 1.2 links the two. Where the right-hand column gives a range, we wrote it down before the final test was run (Chapter 3 explains this pre-registration).

**Table 1.2** Business KPIs and the matching offline measures used in this project

| Business KPI | What it means for the platform | Offline measure in this project | Target set in advance |
|---|---|---|---|
| Viewing from the first screen | More plays start from the top rows, with less scrolling | NDCG@10 (quality of the top 10) and Recall@20 (share of a user's future likes that appear on a 20-title screen) | Ranker beats the two-tower order on NDCG@10 by +0.006 to +0.022 |
| Discovery of the catalogue | Users find titles beyond the obvious hits | Recall@200 of candidate generation over the whole catalogue | Two-tower beats item-kNN by +0.03 to +0.07 |
| Value of context data | Whether to invest in collecting device and session data | Gain in NDCG@10 from adding context features | Gain between −0.002 and +0.004 (roughly zero) |
| Audience for new releases | Return on content spend | Likes per 1,000 new-release impressions in a replay simulation | UCB (c = 0.2) beats standard UCB1 by more than 100 |
| Retention and churn | Fewer cancellations, longer lifetime value | Not measurable offline; needs an A/B test | Not applicable (test plan in Chapter 5) |
| Response time | The home screen loads without a visible wait | Median server time per request on AWS Lambda | No fixed target; reported as measured |
| Cost to serve | Running cost per user | US$ per million home-screen requests | No fixed target; reported as measured |

*Source: Prepared by the authors. NDCG = Normalized Discounted Cumulative Gain; kNN = k-nearest neighbours.*

Retention is the KPI that matters most for revenue, and it is also the one we cannot measure. MovieLens records ratings, not cancellations. Jannach and Jugovac (2019) reviewed the evidence on the business value of recommenders and warn that offline accuracy gains do not always turn into business gains. We take that warning seriously. Hence, the business case below treats the retention effect as an assumption with a range, not as a result.

## 1.6 Scope of the Study

Table 1.3 sets out what this project covers and what it leaves out.

**Table 1.3** Scope of the study

| In scope | Out of scope |
|---|---|
| A 20,000-user sample of MovieLens 25M (random seed 42), with TMDB details for 32,859 of the 33,319 linked movies | Private viewing logs of any Indian OTT platform |
| Four stages: candidate generation, ranking, new-release bandit and serving | Search, artwork personalisation and push notifications |
| Offline evaluation on a time-based split, with a one-time locked test | A live A/B test with real subscribers |
| Context features of hour, day and session length from timestamps; device as a clearly labelled simulation | Real device data (MovieLens has none) |
| Deployment on AWS Lambda, DynamoDB and Zilliz Cloud, measured and then removed | Long-term production operation |
| A local web app that runs the same serving code | A consumer-ready mobile or TV app |

*Source: Prepared by the authors.*

Two scope choices need a word of explanation. First, we used 20,000 users instead of all 162,000 because the project ran on a laptop with 16 GB of memory and no graphics card. Second, the device feature is synthetic. MovieLens does not record devices, so we generated a device label to show that the pipeline can use one. Every result that depends on it is marked as simulated.

## 1.7 Cost-Benefit Analysis

A cost-benefit analysis needs a platform to apply it to. Since we did not work with a real company, we built a hypothetical one, called Platform X, from public figures. All figures in this section and the next come from a script in the project repository (`scripts/capstone_business_case.py`), so every number can be checked and every assumption can be changed.

### 1.7.1 Platform X

Platform X is a mid-sized Indian subscription platform with 15 million paid subscriptions. We chose this size so that its annual subscription revenue is about ₹1,000 crore, which is the band of ZEE5 (₹976 crore in FY25) and SonyLIV (about ₹1,100 to ₹1,200 crore expected in FY26), as shown in Table 1.1.

For revenue per subscription, we divided the industry's 2025 video subscription revenue of ₹148 billion by its 216 million paid subscriptions (FICCI & EY, 2026). That gives an average of ₹685 a year, or about ₹57 a month. The figure looks low next to list prices because so many subscriptions are bundled or sold at discounted mobile-only rates. As a result, Platform X earns about ₹1,028 crore a year from subscriptions.

### 1.7.2 Costs

Table 1.4 lists the costs of building and running the recommender for three years. People are by far the largest item. The cloud serving cost comes from our own measurement on AWS: about US$2.90 per million home-screen requests in the precomputed mode (Chapter 4).

**Table 1.4** Costs of the recommender for Platform X over three years

| Cost item | Basis | Amount |
|---|---|---|
| Build team | 5 people (two ML engineers, a data engineer, a backend engineer, half a product manager and half an analyst) for 6 months at ₹3 lakh a month each (assumption) | ₹90 lakh, one time |
| Integration and experiments | App changes, A/B testing set-up and analysis (assumption) | ₹50 lakh, one time |
| Run team | 3 people after launch for retraining, monitoring and further tests (assumption) | ₹1.08 crore a year |
| Serving on AWS | 540 million requests a month (40% of subscribers open the app daily, 3 times a day; assumption) at US$2.90 per million (measured) and ₹92.77 to the dollar (XE, 2026) | ₹1.45 lakh a month |
| Other cloud | Production vector database, logging, monitoring and retraining compute (assumption) | ₹5 lakh a month |
| **Total, year 1** | Build in months 1 to 6, run in months 7 to 12 | **₹2.33 crore** |
| **Total, three years** | | **₹6.04 crore** |

*Source: Authors' calculation in `scripts/capstone_business_case.py`. Items marked "assumption" are not measured values.*

Interestingly, serving the recommendations is the smallest cost. Even 540 million requests a month cost only about ₹1.45 lakh on AWS Lambda. The money goes into people, not servers.

### 1.7.3 Benefits

The benefit we count is retention. If better recommendations help viewers find something to watch, fewer of them cancel. We modelled this as a small drop in the monthly churn rate, the share of subscribers who leave each month.

We could not find an audited churn figure for Indian OTT platforms, so we assumed a monthly churn of 6% for Platform X and tested 4% and 8% as well. We then looked at three scenarios for how much the recommender lowers churn:

- **Conservative:** 0.05 percentage points (churn falls from 6.00% to 5.95% a month).
- **Base:** 0.15 percentage points.
- **Optimistic:** 0.30 percentage points.

These are deliberately small. For comparison, Netflix attributes more than US$1 billion a year in saved revenue to its recommender (Gomez-Uribe & Hunt, 2015). We do not assume anything close to that.

The benefits start only after the six-month build. From then on, Platform X keeps slightly more subscribers each month, and the gap grows over time because the retained subscribers keep paying. We count subscription revenue only. Extra advertising revenue from more viewing would be an additional upside, and we leave it out.

Chart 1.1 sets the yearly cost of the recommender against the extra revenue in the base scenario and against Platform X's total subscription revenue.

![Chart 1.1 Annual cost of the recommender against extra revenue (base scenario) and total subscription revenue, year 2](../figures/chart1_1_cost_vs_revenue.png)

*Source: Authors' calculation. The scale is logarithmic, so each step on the axis is ten times the previous one.*

The point of this chart is simple. The recommender costs about ₹1.9 crore a year to run, whereas Platform X earns about ₹1,028 crore a year from subscriptions. The recommender pays for itself if it protects even a tiny share of that revenue.

## 1.8 Return on Investment Projection

Table 1.5 puts costs and benefits together over three years. We discounted future cash flows at 12% a year (assumption) to get the net present value (NPV).

**Table 1.5** Three-year return on investment for Platform X

| Measure | Conservative | Base | Optimistic |
|---|---|---|---|
| Drop in monthly churn (assumption) | 0.05 pp | 0.15 pp | 0.30 pp |
| Extra revenue, year 1 | ₹0.82 crore | ₹2.45 crore | ₹4.91 crore |
| Extra revenue, three years | ₹12.02 crore | ₹36.33 crore | ₹73.48 crore |
| Cost, three years | ₹6.04 crore | ₹6.04 crore | ₹6.04 crore |
| Net benefit, three years | ₹5.99 crore | ₹30.30 crore | ₹67.44 crore |
| Return on investment | 99% | 502% | 1,117% |
| Net present value at 12% | ₹4.38 crore | ₹23.63 crore | ₹53.03 crore |
| Payback | Month 21 | Month 12 | Month 10 |

*Source: Authors' calculation in `scripts/capstone_business_case.py`. pp = percentage points. ROI = (benefit − cost) ÷ cost.*

Chart 1.2 shows how the cumulative net benefit builds up month by month. All three lines dip during the build, when there is only cost, and then turn upwards once the system is live.

![Chart 1.2 Cumulative net benefit of the recommender for Platform X under three churn scenarios](../figures/chart1_2_cumulative_net.png)

*Source: Authors' calculation.*

The return figures look high, and we want to be careful with them. They are high because the cost of a recommender is small next to the revenue it protects, not because we assumed a big effect. A more useful way to read the business case is to ask: how small can the effect be before the project loses money? We call this the break-even point.

At 6% monthly churn, the project breaks even over three years if it lowers churn by just **0.025 percentage points**, that is, from 6.000% to 5.975% a month. The break-even point barely moves with the churn assumption: 0.022 points at 4% churn and 0.029 points at 8% churn. Likewise, the base-scenario return stays between 423% and 603% across the same churn range.

All in all, the decision does not hinge on our assumptions being exactly right. It hinges on one question that only a live test can answer: do better recommendations reduce cancellations at all? Chapter 5 describes the A/B test that would settle it.

## 1.9 Risk Matrix

Every project of this kind carries risks beyond the numbers. We scored each risk for likelihood and impact on a scale of 1 to 5. The product of the two gives a score out of 25. Table 1.6 lists the risks with their mitigations, and Figure 1.1 places them on a heat map.

**Table 1.6** Risk register for the recommender

| ID | Risk | Likelihood (1 to 5) | Impact (1 to 5) | Score | Mitigation |
|---|---|---|---|---|---|
| R1 | Offline gains do not appear in live use | 4 | 4 | 16 | Run an A/B test before a full rollout; decide in advance what result counts as success |
| R2 | Personal data handling breaks the Digital Personal Data Protection Act, 2023 | 3 | 5 | 15 | Collect only viewing data needed for recommendations, take clear consent, allow deletion, and keep keys and records encrypted |
| R4 | New users and new titles get poor recommendations (cold start) | 4 | 3 | 12 | Content-based lane from text embeddings, a bandit for new releases and a popularity fallback for users with no history |
| R6 | Tastes change and the model goes stale | 4 | 3 | 12 | Retrain on a fixed schedule and track live quality metrics |
| R3 | Popularity bias narrows what viewers see | 3 | 3 | 9 | Reserved slots for new releases and a guardrail on how much of the catalogue is shown |
| R5 | Slow responses at peak load (for example, during a cricket final) | 3 | 3 | 9 | Precomputed candidates, warm instances and a cached fallback list |
| R9 | Skills gap or loss of a key team member | 3 | 3 | 9 | Documented code, automated tests and a reproducible pipeline |
| R8 | Lock-in to one cloud or database vendor | 2 | 3 | 6 | Open-source Milvus as a fallback; serving code that runs outside AWS (shown by the local web app) |
| R10 | The simulated device feature is mistaken for real evidence | 3 | 2 | 6 | Clear labelling; collect real device data before relying on it |
| R7 | Cloud costs run over budget | 2 | 2 | 4 | Budget alarms; serving is a small share of total cost |

*Source: Prepared by the authors. Score = likelihood × impact.*

![Figure 1.1 Risk heat map: likelihood against impact for the ten risks in Table 1.6](../figures/fig1_1_risk_heatmap.png)

*Source: Prepared by the authors.*

Two risks sit in the red zone. R1 is the risk that the whole business case rests on, which is why we treat a live A/B test as a condition for rollout and not an optional extra. R2 is about trust and law. India's Digital Personal Data Protection Act, 2023 requires a lawful purpose and consent for processing personal data (Ministry of Law and Justice, 2023). A recommender runs on personal viewing history, so privacy has to be designed in from the start. Unsurprisingly, the cost overrun risk (R7) is the lowest: our measurements show that serving is cheap.

## 1.10 Structure of the Report

The rest of this report is organised as follows:

- **Chapter 2** reviews the research on recommender systems, from collaborative filtering to deep learning, context, bandits and serving, and identifies the gap this project addresses.
- **Chapter 3** describes the data, the preprocessing, the exploratory analysis, the architecture, the models and the validation plan.
- **Chapter 4** presents the results against the baselines, maps them to the KPIs above, and explains how the system justifies each recommendation.
- **Chapter 5** discusses what the results mean for a real Indian OTT platform and how a rollout would work.
- **Chapter 6** answers the research questions, gives our recommendations and lists the limitations and future scope.
