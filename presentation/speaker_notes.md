# Six-slide speaker notes

December 2, 2026. Target **4:20**, maximum **4:30**. The timed talk contains **396 spoken words**. Q&A is separate from the timed talk. Timing is estimated and needs an aloud rehearsal.

The marked passages are the exact spoken script in [script.md](script.md). Cues and mathematical reminders are preparation material, not extra sentences to add to the talk.

## Slide 1 - Title

**0:00-0:10 (10 seconds).**

**Cue:** Introduce the topic without reading the institution or date.

<!-- spoken:start -->
Our project studies how a learner balances exploration and exploitation when rewards are uncertain, using multi-armed bandits.
<!-- spoken:end -->

**Preparation:** Enter team names in tex/style.tex before submission.

## Slide 2 - Introduction

**0:10-0:45 (35 seconds).**

**Cue:** Explain exploitation in terms of the highest current expected-reward estimate.

<!-- spoken:start -->
In a stochastic bandit, each arm has an unknown reward distribution. We observe only the chosen arm's reward. Exploitation selects the arm with the highest estimated expected reward from observations so far. Exploration gathers information that might change that ranking. We study how these choices affect cumulative regret, using probability theory and a simulation calibrated from click data.
<!-- spoken:end -->

**Preparation:** The next slide gives the general arms a concrete meaning through historical CTRs.

## Slide 3 - Real-world-calibrated Bernoulli bandit

**0:45-1:25 (40 seconds).**

**Cue:** Point at the eight item IDs and CTR percent scale. Do not read all eight values.

<!-- spoken:start -->
The eight arms correspond to eight selected items in the Open Bandit Dataset. Each bar is historical clicks divided by impressions, using campaign all, random logging, and position two. Item sixty has the highest fitted CTR, about one percent. The black Wilson intervals describe uncertainty in the historical estimates under binomial sampling assumptions. We fix these estimates as the simulator's reward probabilities. They do not establish a certain real-world ranking.
<!-- spoken:end -->

**Preparation:** The displayed Wilson intervals are marginal historical estimation intervals under binomial assumptions. Item 60 is best in the fitted vector, not known to be population-best. The CTR estimate is clicks/impressions.

## Slide 4 - Methodology

**1:25-2:30 (65 seconds).**

**Cue:** Explain that historical data estimate probabilities, while 100,000 counts fresh simulated decisions.

<!-- spoken:start -->
The selected arms have forty-five thousand five hundred and five historical impressions. We use them to estimate probabilities. Each round then chooses an arm, generates a fresh Bernoulli reward, and updates the learner. No historical row is consumed, allowing one hundred thousand rounds in each of five hundred independent runs. We compare random selection, epsilon-greedy, Hoeffding-based UCB1, and Thompson Sampling from Beta posteriors. The rewards remain Bernoulli. Pseudo-regret sums expected-reward gaps relative to the best fitted arm, rather than differences between realized clicks.
<!-- spoken:end -->

**Preparation:** Use X_t for binary rewards and R_T for cumulative pseudo-regret. The full reward law holds conditional on the history and selected arm: \(X_t\mid\mathcal H_{t-1},A_t=i\sim\operatorname{Bernoulli}(\widehat p_i)\). Independent potential draws support adaptive sampling, but the entire observed reward sequence is not asserted to be independent. The fixed historical probabilities are hidden from the policies. The historical sample size estimates the model; the horizon counts new model-generated decisions. The reason for the name pseudo-regret is the expected-reward definition, not the use of simulation.

## Slide 5 - Numerical results

**2:30-3:35 (65 seconds).**

**Cue:** Explain the UCB1 mean-plus-bonus decision using the curve, rather than adding another formula.

<!-- spoken:start -->
Lower regret is better. Final means are about six hundred thirty-five for random, one hundred twenty-four for epsilon-greedy, five hundred ninety-three for UCB1, and sixty-eight for Thompson Sampling. Why does UCB1 keep exploring? An arm sampled less often receives a larger confidence bonus. Our click-rate gaps are tiny, so these optimistic scores keep weaker arms competitive. UCB1 must sample them more to reduce their bonuses. Its general Hoeffding bounds do not adapt to the low Bernoulli variance. This is compatible with its logarithmic expected-regret bound. Shading shows pointwise confidence intervals for mean regret across runs. These findings apply to this fitted environment.
<!-- spoken:end -->

**Preparation:** Point to the blue curve while explaining that fewer pulls give an arm a larger bonus. Do not say UCB1's guarantee fails, that rare clicks directly enlarge its variance-independent bonus, or that all UCB algorithms perform poorly. The numerical Q&A gives endpoint diagnostics. The table and curves retain exactly the saved E1 values.

## Slide 6 - Exploration sensitivity and conclusion

**3:35-4:20 (45 seconds).**

**Cue:** State the conditional Monte Carlo interval meaning, then give the resample/refit/repeat description.

<!-- spoken:start -->
Too little exploration can preserve an early mistake. Too much keeps sacrificing expected reward through random pulls. Point one has the lowest mean among the tested values. Black bars are ninety-five percent confidence intervals for mean regret, conditional on fitted CTRs. Separately, we assess CTR uncertainty by resampling historical clicks, refitting probabilities, and repeating simulations for each refit. Follow-up gap comparisons preferably use real-data-calibrated two-arm systems.
<!-- spoken:end -->

**Preparation:** Use a lucky early click as the concrete example for insufficient exploration. Explain ongoing expected-reward loss for excessive fixed exploration. 'Lock in' is a possible finite-horizon outcome and can be permanent for epsilon zero; with positive epsilon it need not persist forever. Mention the bootstrap/refit/repeat sequence aloud. The Q&A explains the preferred two-arm design, the synthetic transformation, alternative eight-arm sets, and the full CTR-uncertainty implementation. E3/E4 already have saved results: 'follow-up' means extending their interpretation beyond this short RQ1/RQ2 talk.

## Q&A reference - outside the timed talk

Use the first paragraph of an answer for a short response. The equations and implementation details are available for follow-up questions. Do not read this section as part of the 4.5-minute presentation.

### What does exploitation mean, and do we know which arm is truly best?

Exploitation chooses the arm with the highest current estimate of expected reward, using observations collected so far. It uses current knowledge to earn reward. The estimate can be wrong, which is why exploration is needed. In epsilon-greedy, exploitation uses the running sample mean, with random tie-breaking.

The simulator and evaluator know the fixed fitted probabilities; the policies do not. The best fitted arm is the arm with the largest historical CTR in this model. This does not establish the best arm in the real population.

### How can 45,505 historical impressions produce 100,000 rounds?

The 45,505 impressions refer to the eight selected arms at position 2, not the entire raw OBD file. They estimate eight probabilities once. A simulated round then chooses an arm, generates a new binary reward using that arm's fixed probability, and updates the policy. The simulator repeats this decision process 100,000 times. It never runs out of historical rows because it is sampling a probability model.

For a chosen arm i, generate a fresh independent random number U_t from Uniform(0,1), then return X_t = 1 if U_t < p_hat_i and 0 otherwise. The implementation uses a seeded NumPy generator to make the equivalent Bernoulli draw. Only that chosen arm's reward is revealed. Policies start afresh in every replication, and 500 independent replications are run per main setting. The probabilities stay fixed within each main run. Historical click observations are not revealed to the learner as an initial training set.

For binary data, sampling from Bernoulli(clicks/impressions) is distributionally equivalent to sampling a historical zero-or-one observation with replacement within that arm. This equivalence concerns the fitted marginal model. It does not reproduce user context, time dependence, or live recommendation performance. More simulation rounds reduce simulation error but do not add historical information about the population CTRs.

### Why call the metric pseudo-regret? Is that because the historical sample is smaller than the horizon?

No. The name comes from the metric's definition. We add differences in expected reward probabilities, rather than differences between the particular realized clicks. Simulation makes the fitted means available to the evaluator, so this metric is easy to calculate. The relative sizes of the historical sample and horizon do not determine whether regret is pseudo-regret.

\[
R_T=\sum_{t=1}^T(\widehat p^*-\widehat p_{A_t}),
\qquad \widehat p^*=\max_i\widehat p_i.
\]

This is the expected-reward opportunity cost along the actual sequence of selected arms. It is still random across runs because the choices depend on random observations and policy decisions. A realized reward shortfall, T p_hat_star minus the sum of observed rewards, also contains click noise and can even be negative. Under the simulator's assumptions, its expectation equals expected pseudo-regret by conditional expectation. An individual click cannot make an inferior arm optimal in expected reward.

### Why does UCB1 explore so much here? Has its guarantee failed?

UCB1 ranks an arm using its estimated mean plus an uncertainty bonus. An arm sampled less often gets a larger bonus, keeping its optimistic score competitive. The CTR gaps are small, so UCB1 must spend many pulls shrinking those bonuses. Canonical Hoeffding bounds cover all rewards in [0,1] and do not adapt to the small variance of these rare Bernoulli clicks. This can be conservative over our finite horizon.

After initialization, its index is
\[
\overline X_i(t-1)+\sqrt{\frac{2\ln t}{N_i(t-1)}}.
\]

The learner's running mean, X_bar_i, is distinct from the fixed historical p_hat_i. At the end of E1, the mean bonuses across runs range from about 0.0369 to 0.0463, whereas the best-versus-second fitted gap is about 0.00474. These are probability units. Absolute bonus size alone does not determine which arm wins, since every index has a bonus. The mechanism is the difference in bonuses: for items 47 and 60, the mean bonus difference is about 0.00475, comparable to their fitted gap. This illustrates why the less-sampled weaker arm can remain competitive. These are across-run endpoint diagnostics, not exact indices at every decision. The best arm receives about 16.9% of UCB1's total pulls here.

The logarithmic expected-regret bound for a stationary bounded-reward bandit with fixed positive gaps remains valid. It is an upper bound, and it does not promise the lowest finite-horizon regret or small constants for every instance. A finite plot does not prove an asymptotic growth rate. We are discussing canonical UCB1, not every algorithm in the UCB family.

### How does Thompson Sampling use probability, and are its rewards Beta distributed?

The rewards are Bernoulli. Beta distributions describe the learner's uncertainty about the unknown arm probabilities. Starting from Beta(1,1), s successes and f failures give a Beta(1+s,1+f) posterior. At each decision, Thompson Sampling draws one candidate probability per arm and chooses the largest draw.

Only the simulated observations update these posteriors. The historical CTR estimates define the environment; they do not become prior pseudo-counts. Thompson's posterior uncertainty, UCB's bonuses, historical CTR uncertainty, and Monte Carlo uncertainty have different roles. Good performance here is an instance-specific finding.

### Are the low- and high-exploration explanations academically justified?

Yes. With too little exploration, a lucky early click can make a suboptimal arm look best, and the algorithm may not gather enough contrary evidence within the horizon. With epsilon zero, a suboptimal arm that has a positive estimate can exclude an optimal arm whose estimate is still zero. With positive epsilon, this need not be permanent, but correction can be slow.

With too much fixed exploration, uniform random choices continue even after a strong arm has been identified. For rounds after initialization, the conditional expected loss contributed by the explicit exploration branch is
\[
\epsilon\left(\widehat p^*-\frac{1}{K}\sum_i\widehat p_i\right).
\]

This is positive unless all arms have equal means. Summing it gives a linear contribution in the horizon for fixed positive epsilon. Exploration also has a learning benefit earlier, so the finite-horizon trade-off matters. Epsilon 0.10 has the lowest sample mean among the five fixed values tested here, not a universally optimal value. We do not claim significance from a visual comparison of intervals.

### What is our preferred way to study reward-gap sensitivity?

Use several two-arm systems based on actual empirical CTRs. Keep item 60 as the best fitted arm, and pair it with items 47, 37, and 71. Hold K=2, the best fitted probability, policies, horizon, and replication budget fixed. These pairs have gaps of approximately 0.004743, 0.005696, and 0.009423, respectively. Each remains an OBD-calibrated Bernoulli simulation.

Compare both optimal-arm selection or suboptimal pulls and cumulative pseudo-regret. A smaller gap makes identification harder but also reduces the cost of each suboptimal pull, so regret need not change monotonically with the gap. The competing arm changes, and its Bernoulli variance p(1-p) changes too. This design compares realistic fitted instances; it does not isolate a causal gap effect while fixing variance. Compare the pairs with one another, not directly against an eight-arm system as if only the gap had changed.

These three pairs already have executed E3 records in this repository. The presentation's follow-up refers to developing and presenting their interpretation. It does not mean that we have yet to execute them. See [saved E3](../results/data/full/E3.json) and [pair implementation](../experiments/gap_sensitivity.py).

### Could we control gaps through a synthetic transformation?

Yes. Starting from the fitted vector, define
\[
p_i^{(\lambda)}=\widehat p^*-\lambda(\widehat p^*-\widehat p_i).
\]

This keeps the best mean fixed and scales each gap by lambda. For 0 < lambda < 1, gaps shrink; lambda=1 recovers the original vector. Lambda=0 makes every arm tied and removes the unique-best identification question. Lambda>1 widens gaps only when every transformed probability remains in [0,1]. For nonnegative lambda, the upper bound is already p_hat_star <= 1, and the lower bound requires lambda <= p_hat_star / max_i(p_hat_star-p_hat_i) when a positive gap exists.

These are synthetic environments anchored to OBD estimates. Except at lambda=1, the transformed means are not the observed CTRs, so we must label them explicitly. The original data would remain unchanged. This transformation controls the gap vector more systematically, but Bernoulli variances p_i^(lambda)(1-p_i^(lambda)) also change. It does not solve the variance confounding. No transformed experiment is included in the displayed results.

### Could we instead choose other sets of eight real-data-derived arms?

Yes. Select other eligible items at the same campaign, logging policy, and position, using a documented selection rule and the same impression/click thresholds. Keep eight arms, the algorithms, horizon, and replication budget fixed. Where feasible, retain the same best fitted arm and vary which seven lower-CTR items accompany it.

This preserves direct empirical CTR calibration and studies how composition affects learning. It changes the full vector of gaps, the competitors' means and variances, and possibly estimation precision. Merely changing the best-versus-second gap does not hold all other difficulty factors fixed. Report the complete arm vector and historical counts, rather than attribute every difference to one gap. This is an alternative design, not a completed result in these slides. The currently selected eight-arm configuration is unchanged.

### How do we implement CTR-uncertainty analysis?

We use two complementary methods. Wilson intervals describe uncertainty around each historical CTR. Separately, an arm-wise bootstrap resamples historical click outcomes, refits the probability vector, and repeats bandit simulations. This checks how conclusions depend on the fitted historical rates, beyond ordinary simulation randomness.

For item i with n_i impressions and fitted rate p_hat_i, draw
\[
\widetilde c_i^{(b)}\sim\operatorname{Binomial}(n_i,\widehat p_i),
\qquad \widetilde p_i^{(b)}=\widetilde c_i^{(b)}/n_i.
\]

For binary observations, this is exactly equivalent to resampling n_i observed zeros and ones with replacement within the arm. We keep each historical n_i and the selected item IDs fixed. This assumes the within-arm observations can be treated as independent samples. It does not reconstruct time or user dependence.

The saved full E4 analysis uses:

1. **20,000 inexpensive bootstrap vectors** to summarize CTR quantiles and how often each item has the highest fitted rate. These frequencies are bootstrap diagnostics, not Bayesian posterior probabilities or certainty about the population winner. The implementation uses its stored argmax convention when a draw has a tie.
2. **20 outer bootstrap vectors**, shared across policy comparisons. For each vector and each of fixed epsilon 0.10, UCB1, and Thompson Sampling, reset the policy and run **50 independent inner replications of 50,000 rounds**. Recompute the best fitted arm and pseudo-regret benchmark for each outer vector. Its winning item can differ from the original item 60.
3. Compute each outer vector's mean regret from its 50 inner runs. Summarize the 20 outer means separately from the inner-run confidence intervals. Do not treat all 1,000 inner runs as 1,000 independent historical resamples. The variation of outer means includes historical resampling variation and remaining inner Monte Carlo noise. Twenty outer vectors give a limited sensitivity study, not a precise general guarantee.

The random seeds are documented and policy/reward streams are separate. These E4 budgets differ from E1/E2's 500 runs of 100,000 rounds. The main regret figures do not include this outer uncertainty. The bootstrap conditions on the already selected eight items and cannot correct the original selection on the same data, historical dependence, or distribution shift. Wilson intervals also rely on binomial sampling assumptions and are marginal, approximate intervals rather than simultaneous selection-adjusted guarantees. See [uncertainty implementation](../experiments/uncertainty_analysis.py) and [saved E4](../results/data/full/E4.json). E4 already exists; the short talk introduces its method without adding an E4 result chart.

### What exactly do the black error bars and shaded bands mean?

They are approximate 95% Student's t confidence intervals for mean pseudo-regret across 500 independent runs, conditional on a fixed fitted probability vector. They quantify uncertainty in the estimated simulation mean. They are not the spread containing 95% of individual runs, a standard-deviation bar, a reward gap, or historical CTR uncertainty.

The formula is mean +/- t_(0.975,499) times s/sqrt(500), with sample SD using ddof=1 and t critical value 1.96472939. Curve bands are pointwise, not simultaneous. Historical Wilson intervals describe the calibration data; Thompson posteriors describe what the policy has learned from simulated observations; UCB bonuses guide optimistic choices. None of these should be substituted for the plotted Monte Carlo intervals.

E1 and E2 use independent experiment seeds. Their epsilon 0.10 mean regrets are 123.6491 and 123.2788 respectively. The main table uses E1; the sensitivity chart uses E2.

### What can we conclude about real recommendations?

We can explain policy behavior in a stationary Bernoulli model calibrated from historical click observations. The main conclusions are conditional on the selected items and fitted rates. They do not establish deployment performance, a universal policy ranking, or population-optimal recommendations. The CSV lacks an explicit logging-policy label; uniform 0.0125 propensities and checked reference counts corroborate the documented random/all provenance.

