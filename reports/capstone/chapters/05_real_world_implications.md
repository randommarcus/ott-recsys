# Chapter 5: Real-World Implications of Results

The results in Chapter 4 are offline numbers on MovieLens. A platform manager would rightly ask what they mean for viewing hours, subscriber churn and rupees. We cannot answer that directly without a live test. However, the results do point to clear priorities, and the serving measurements give real cost figures. This chapter turns them into practical guidance for an Indian OTT platform.

## 5.1 What the Results Mean for an Indian OTT Platform

The Indian market has three features that shape how these results apply.

**Scale with thin margins.** India has about 60 crore OTT users and nearly 15 crore active paid subscriptions (e4m Staff, 2025a), and the largest service reports about 280 million paying subscribers (Business Standard, 2025). Yet average revenue per user is low, and most broadcaster-owned services are still loss-making (Gupta, 2025). Hence, any recommender must be cheap to run per request. Our measured cost of about ₹269 per million requests shows that serving is not the barrier. Even at the scale of Platform X (540 million requests a month), it costs about ₹1.45 lakh a month.

**Many languages and a fast-growing TV audience.** Indian platforms run catalogues in many languages; ZEE5, for example, offers content in 12 (e4m Staff, 2025b). Connected TV viewing grew by 87% in a year to 129.2 million users (e4m Staff, 2025a). Two of our design choices matter here. First, the content lane works from text descriptions, so it can place a new regional title that has no ratings yet, provided the description is good. Sentence models that handle Indian languages would be needed for that. Second, the device context showed little value in our data, but our data has no real device. A shared family TV and a personal phone are exactly the case where device may matter, so it should be tested with real logs before anyone dismisses it.

**Expensive content that needs an audience.** Content is the largest cost for any OTT platform. Our exploratory analysis showed that new titles get only about 13% of attention, and that a model trained on history buries them. The reserved shelf with a bandit gives a platform a controlled way to find an audience for new titles at a known cost.

## 5.2 Where the Value Comes From

### 5.2.1 The Ranker Comes First

The single biggest gain came from the learned ranker: about 18% better ordering of the top 10, and a rise from 18.8% to 21.0% in the share of a user's future likes that land on the first screen. In business terms, more of the titles a person will actually enjoy appear where they look first. Gomez-Uribe and Hunt (2015) tie this kind of improvement to fewer cancellations at Netflix, and that is the mechanism we would expect in India too: a viewer who finds something good quickly is less likely to leave.

Interestingly, the gain did not come from new data. Every input to the ranker was already available to the two-tower model or to NCF. For a platform, that is good news. A learned ranker is a modelling investment, not a data-collection programme.

### 5.2.2 Test Context Before Paying for It

The problem statement put real-time context at the centre. On our data, context added less than 1%, and time of day on its own made the result slightly worse. We would not conclude that context is useless for Indian OTT, because MovieLens has UTC timestamps and rating sprees, not local evenings and viewing sessions. However, the synthetic test showed that even a strong planted device effect moves the offline metric only a little.

Hence, our advice is to treat context as a cheap hypothesis, not as a feature to build first:

- log real local time, device type and play sessions properly;
- add those inputs to the ranker, which already supports them;
- keep them only if a live test shows a gain.

### 5.2.3 Promoting New Releases Has a Price Worth Paying

Reserving the last two of 20 slots left the top 10 untouched and lowered the share of future likes on screen by 1.4 percentage points. In return, new titles reach viewers at all: without the shelf, none of them reached the ranker's top 20 in our validation runs. With it, tuned UCB captured 94% of the possible gain over random selection (SIMULATION, NOT AN A/B TEST).

The choice of bandit is a business decision as much as a technical one. Tuned UCB earned the most but concentrated impressions on a few titles. Thompson sampling earned about 4% less but spread exposure more evenly. A platform that mainly wants viewing should prefer tuned UCB. A platform with visibility commitments to producers or content partners may prefer Thompson sampling, or tuned UCB with a minimum number of impressions per title.

### 5.2.4 Fix Speed Before Scaling

The ranker takes about 85% of the server time. Two cheap steps should help: giving the function 1,769 MB of memory, which AWS ties to one full processor core (Amazon Web Services, n.d.-e), and testing a ranker with fewer trees. The other priority is the cold start. A user who hits a freshly started function waits more than two seconds. Loading the data during start-up, rather than on the first request, is the first fix to try. Keeping instances warm all the time works too, but it costs money around the clock.

**Precomputed or live?** Precomputed candidates are exact, faster and cheaper. Live search adds about 31 ms and returns about 93% of the same top 18, but it reflects catalogue changes at once. A practical design serves precomputed candidates by default and uses live search only where freshness matters, such as a "New this week" row.

## 5.3 Implications for Each Team

**Table 5.1** What the results mean for each team in an OTT business

| Team | Implication | Action |
|---|---|---|
| Product | The first screen can be made noticeably more relevant with existing data | Prioritise the learned ranker; test the home screen first |
| Content and acquisition | New titles need a guaranteed route to viewers | Use the reserved shelf; agree with partners on the exposure rule (tuned UCB or Thompson) |
| Marketing and CRM | Recommendations reduce search effort, which may reduce churn | Use the ranker's lists in emails and push messages; measure retention per segment |
| Data engineering | Context needs better logs, not more models | Log local time, device and play sessions before investing in context models |
| Finance | Serving costs are small; people and testing costs dominate | Budget for the team and a proper A/B test, not for servers |
| Legal and compliance | Viewing history is personal data under the DPDP Act, 2023 | Consent, purpose limits, deletion on request and short log retention |

*Source: Prepared by the authors.*

## 5.4 Rolling Out in Practice

A recommender should not go from a laptop to every subscriber in one step. Table 5.2 sets out a phased rollout with a clear gate at each stage.

**Table 5.2** A phased rollout plan

| Phase | Duration | What happens | Gate to move on |
|---|---|---|---|
| 1. Data readiness | 4 to 6 weeks | Log plays, watch time, local time, device and sessions; set up consent and retention rules | Logs complete and checked; privacy review passed |
| 2. Offline rebuild | 6 to 8 weeks | Retrain the two-tower, NCF and ranker on the platform's own data; repeat the time-based tests against baselines | Ranker beats the current system offline, with predictions written down first |
| 3. Shadow mode | 2 weeks | Run the new system next to the old one without showing its results; compare lists, speed and errors | No errors; latency within limits |
| 4. A/B test | 4 to 8 weeks | Show the new system to a random share of users (Section 5.5) | Primary metric improves; no guardrail breaks |
| 5. Gradual rollout | 4 weeks | Move from 10% to 50% to 100% of users, watching the guardrails | Stable metrics at each step |
| 6. Ongoing | Continuous | Retrain on a schedule; track quality; re-tune the bandit as the catalogue grows | Monthly review |

*Source: Prepared by the authors.*

## 5.5 What a Live A/B Test Would Measure

Before any rollout, the system should go through an A/B test, where a random share of users gets the new recommender and the rest keep the current one, over the same period (Kohavi et al., 2020). Table 5.3 sets out the metrics.

**Table 5.3** Proposed A/B test plan

| Role | Metric |
|---|---|
| Primary | Viewing hours per active user per week |
| Secondary | Share of plays started from the first row; new-release plays; 30-day subscriber retention |
| Guardrails (must not get worse) | 95th-percentile response time; error rate; share of the catalogue shown at least once; "not interested" actions and complaints |
| Design | Randomise by user; run at least two full weeks to cover weekly patterns; fix the sample size in advance |

*Source: Prepared by the authors.*

**Why viewing hours, not churn, is the primary metric.** Churn is the KPI that drives the ROI in Chapter 1, but it is very hard to measure directly. Table 5.4 shows how many subscribers each group would need to detect a given cut in monthly churn from 6%, with the usual settings of 95% confidence and 80% power.

**Table 5.4** Subscribers needed per group to detect a cut in monthly churn from 6%

| Cut in monthly churn | Meaning (Chapter 1) | Subscribers per group |
|---|---|---|
| 0.025 percentage points | Break-even | About 1.41 crore |
| 0.05 percentage points | Conservative scenario | About 35 lakh |
| 0.15 percentage points | Base scenario | About 3.9 lakh |
| 0.30 percentage points | Optimistic scenario | About 96,000 |

*Source: Computed by the authors with the standard two-proportion sample-size formula.*

The table makes an important business point. Platform X has 1.5 crore subscriptions, so it cannot even form two groups large enough to detect a break-even effect in one month. The base and optimistic scenarios, however, are testable. Hence, a sensible plan is to make viewing hours the primary metric, which responds faster and with less noise, and to keep a small long-term holdout group (for example, 5% of users) on the old system for several months to track retention. A clear rise in viewing, together with no fall in retention, would be enough to justify the rollout. A proven cut in churn of the base size would confirm the business case.

The bandit needs the live test most of all. Its numbers in this report come from a simulation, and its real value depends on how often people click a new title, which the simulation does not model.

## 5.6 Build or Buy?

Cloud providers offer managed recommendation services, and for a platform without a data science team they are a sensible starting point. Table 5.5 compares the two routes.

**Table 5.5** Building in-house compared with a managed service

| Factor | Build (this project's route) | Buy (managed service) |
|---|---|---|
| Time to launch | Months | Weeks |
| Specialist staff | Needed (data scientists, ML engineers) | Fewer |
| Control over ranking logic, such as reserved slots | Full | Limited to the service's options |
| Evaluation | Fully transparent and repeatable | Partly hidden |
| Running cost per request | Very low, as measured | Usually higher, priced per request or per hour |
| Lock-in | Low; open-source parts and portable code | Higher |
| Best for | Platforms where recommendation is core to the product | Smaller platforms or a first version |

*Source: Prepared by the authors.*

For a large Indian platform, where recommendation drives what most viewers see, building in-house makes sense, and this project shows that it need not be expensive to run. The hard part is the people and the discipline of evaluation, not the servers. A smaller regional platform may be better served by starting with a managed service and moving in-house later.

## 5.7 Risks Revisited

Chapter 1 scored ten risks before the work began. The results change how some of them look.

- **R1, offline gains not appearing live,** remains the top risk. Our results make the case for testing stronger, but they cannot remove the risk. Section 5.5 shows that even the test itself needs careful design.
- **R4, cold start,** is reduced. The content lane and the bandit both worked in our tests.
- **R5, slow responses at peak load,** looks smaller for warm requests (91 ms) but larger for cold ones (over two seconds). The fixes in Section 5.2.4 address it.
- **R3, popularity bias,** is partly addressed. The two-tower model reaches about twice as much of the catalogue as item-kNN, but tuned UCB concentrates new-release exposure. A coverage guardrail is needed.
- **R7, cloud cost overrun,** is confirmed as low. Serving is a small share of total cost.
- **R10, the simulated device being taken as evidence,** is managed by labelling every simulated element, in the report and in the web app.

## 5.8 Summary of Recommendations

If we were advising an Indian OTT platform on the basis of this work, we would recommend the following:

1. **Invest first in a two-stage system with a learned ranker.** It gave the largest and most reliable gain, using data the platform already has.
2. **Test context before building around it.** Log real local time, device and sessions, and let a live test decide.
3. **Reserve the last two slots of the first screen for new releases**, filled by a tuned bandit, and choose between tuned UCB and Thompson sampling based on how much even exposure matters to the business.
4. **Serve precomputed recommendations by default**, add live vector search where freshness matters, and fix the ranker's speed and the cold start before scaling up.
5. **Prove it online.** Run an A/B test with viewing hours as the primary metric, clear guardrails and a long-term holdout for retention, before a full rollout.
