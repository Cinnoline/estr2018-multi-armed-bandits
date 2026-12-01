# Mathematical preparation and Q&A

Verified December 1, 2026. The main two-presenter speech follows the finalized 100,000-round slides. Short answers aim for about ten seconds; equations and evidence are for Q&A, not additional timed speech. No experiment is rerun for this script revision. See [the audit](../docs/presentation_verification.md) for exact numerical checks and Gemini corrections, and [the experiment record](../docs/additional_experiment_results.md) for reproducible calculations and new results.

Notation throughout: $\widehat p_i$ is a historical fitted CTR, $\overline X_i(t)$ is the learner's empirical mean, and $\widetilde p_i(t)$ is a Thompson posterior draw. $X_t$ is the binary reward and $R_T$ is cumulative pseudo-regret. They are not interchangeable.

## 1. What is the practical motivation?

**Short answer:** A platform wants to earn clicks while learning which products are effective from feedback on only its own choices.

**Further explanation:** The scientific aim is to compare exploration mechanisms in a standard stationary stochastic bandit. The practical example motivates partial feedback and the cost of experimentation. We do not claim to build a complete recommender or optimize purchases.

**Evidence:** [proposal](../proposal/proposal.tex), [slide introduction](tex/introduction.tex), and the OBD provider reference [R4] below.

## 2. Are we modeling consumers or the recommendation platform?

**Short answer:** The decision maker is the platform selecting a product to display. A user supplies click/no-click feedback.

**Further explanation:** Product = arm, display choice = action, click = reward one, no click = zero. Maximizing cumulative expected clicks is equivalent to minimizing expected opportunity cost relative to the best fixed arm within the fitted model. Users are not the learning policy, and clicks are not purchases or satisfaction.

**Evidence:** [environment](../src/mab_project/environment.py), [R4].

## 3. Why choose the Open Bandit Dataset?

**Short answer:** It gives real binary feedback and realistic, rare click rates for a tractable probability model.

**Further explanation:** OBD was originally designed to support off-policy evaluation, but our project uses its observations for Bernoulli calibration. This is a different use of the dataset. Its realistic probability scale reveals how generic confidence optimism and Bayesian learning can differ from a convenient high-success synthetic example.

**Evidence:** [data description](../docs/sources.md), [R4]. This motivation is a design rationale, not a theorem about dataset superiority.

## 4. Where was the data downloaded from?

**Short answer:** The matching Hugging Face repository is `zozonext/open-bandit`, under `random/all/all.csv`, originally provided by ZOZO.

**Further explanation:** [The published file](https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv) has SHA-256 `f24fdf91e38de41dcd15f2482279358766556be04155b35882e327b465d104b7` and size 695,501,426 bytes, exactly matching the local CSV. The user also confirmed this exact folder URL during the task. This establishes a user-confirmed, byte-identical public source and its random/all path. Original browser download history is not stored. The mirror file's last-commit identifier is `57a688e61621780528b03984990e3cf6ebc7a993`.

**Evidence:** [audit provenance](../docs/presentation_verification.md), Hugging Face file metadata and [provider](https://research.zozo.com/data.html). Do not confuse the full file's 1,374,327 rows with the selected arms' 45,505 impressions.

## 5. Why select eight arms?

**Short answer:** Eight keeps experiments interpretable while covering a range of observed CTRs. It is an experimental choice, not an optimality theorem.

**Further explanation:** There are 80 observed item IDs, 0–79. At position 2, 79 satisfy at least 1,000 impressions and five clicks. The selection notebook chooses distinct items nearest eight evenly spaced eligible-CTR quantiles, then sorts by CTR. IDs are 71, 74, 16, 76, 53, 37, 47, 60. Selection on observed CTRs affects population interpretation. Position 2 was explicitly chosen in the notebook; it was not the position with highest aggregate CTR.

**Evidence:** [selection notebook](../data/scripts.ipynb), [config](../configs/selection.json), [preprocessing](../src/mab_project/preprocessing.py). The provider's 0–80 wording is inconsistent with the observed 80 IDs; use the measured count and the original repository's 0–79 action description.

## 6. Why are most rewards zero?

**Short answer:** The fitted click probabilities are only about 0.081%–1.024%, so a click is rare even for the best fitted arm.

**Further explanation:** For Bernoulli($p$), $P(X=0)=1-p$ and $\operatorname{Var}(X)=p(1-p)$. For item 60, the model produces a click roughly once per 98 pulls on average, not at a guaranteed regular interval. Consecutive failures remain informative. A rare reward does not mean an empirical mean is always zero, especially after thousands of pulls.

**Evidence:** [selected statistics](../data/processed/selected_arms.csv), [environment](../src/mab_project/environment.py).

## 7. How are the Bernoulli probabilities estimated?

**Short answer:** Each historical fitted CTR is clicks divided by impressions. The simulator fixes these estimates as its arm probabilities.

**Further explanation:** $\widehat p_i=c_i/n_i$, and $X_t\mid\mathcal H_{t-1},A_t=i\sim\operatorname{Bernoulli}(\widehat p_i)$. The unknown real population probability need not equal this estimate. The learner's running $\overline X_i$ comes from its simulated interactions and can be noisy or affected by adaptive sampling. It is not given $\widehat p_i$. Thompson's $\widetilde p_i$ is yet another quantity: a random candidate drawn from a posterior.

**Evidence:** [preprocessing](../src/mab_project/preprocessing.py), [policy](../src/mab_project/algorithms.py), [simulator](../src/mab_project/simulation.py).

## 8. How can fewer historical impressions support 100,000 rounds?

**Short answer:** Historical data estimate probabilities. Each round generates a fresh model-based reward; it does not consume a historical row.

**Further explanation:** The implementation draws a fresh uniform number and returns one when it is below the chosen fitted probability. Repeating this has no horizon limit from the historical sample size. It is distributionally equivalent to independent within-arm binary resampling with replacement. More rounds or replications do not create additional real-world information or remove calibration uncertainty.

**Evidence:** `BernoulliBandit.pull` in [environment.py](../src/mab_project/environment.py). The raw file has more than 100k rows, but the selected eight-arm subset has 45,505 impressions.

## 9. Are we using historical replay?

**Short answer:** No. We generate fresh Bernoulli rewards from fitted CTRs, not chronological or action-matching log replay.

**Further explanation:** There is no reward consumption without replacement, timestamp-driven action matching, or propensity-weighted replay experiment. Preprocessing makes daily CTR aggregates from timestamps; that does not evaluate policies on a log. E4 resamples historical click counts to refit environments, which is also not replay. The dataset may support other methods, but they are not implemented here.

**Evidence:** [environment](../src/mab_project/environment.py), [preprocessing](../src/mab_project/preprocessing.py), [experiment definitions](../experiments/run_experiments.py).

## 10. What is cumulative pseudo-regret?

**Short answer:** It adds the expected click probability lost on each chosen arm compared with the best fitted arm.

**Further explanation:**

$$R_T=\sum_{t=1}^T(\widehat p^*-\widehat p_{A_t})=\sum_i\Delta_iN_i(T),\qquad
\Delta_i=\widehat p^*-\widehat p_i.$$

It is random because choices depend on rewards and policy randomization. The mean across runs estimates $\mathbb E[R_T]$. A realized shortfall $T\widehat p^*-\sum_tX_t$ additionally includes reward noise; it may be negative, although its expectation equals expected pseudo-regret. “Pseudo” is about this mean-based definition, not the fact that a simulation is used.

**Evidence:** [metrics](../src/mab_project/metrics.py), [simulation](../src/mab_project/simulation.py); [R1, R2]. The book often uses regret notation for an expectation, whereas this project writes the path-dependent quantity as $R_T$ and its expectation separately.

## 11. Why can cumulative pseudo-regret never decrease?

**Short answer:** Every increment is a nonnegative fitted reward gap. Better learning reduces its growth rate, not past accumulated loss.

**Further explanation:** Since $\widehat p^*$ is maximal, $\Delta_{A_t}\ge0$ on every path. $R_T/T$, future-window regret rates, or suboptimal-selection frequencies can fall while $R_T$ increases. Small floating-point count-versus-time-sum discrepancies are numerical rounding, not negative theoretical regret.

**Evidence:** [metrics](../src/mab_project/metrics.py), [new long-horizon record](../docs/additional_experiment_results.md).

## 12. Why does UCB1 perform poorly here?

**Short answer:** Small mean gaps are offset by larger bonuses for less-sampled arms, so generic bounded-reward optimism keeps weaker arms competitive.

**Further explanation:** Main-run mean bonuses at the next-decision diagnostic range from 0.03688 to 0.04631. The top-two gap is 0.00474294. The relevant comparison is

$$U_i-U_*=(\overline X_i-\overline X_*)+(b_i-b_*).$$

For items 47 and 60, the mean bonus difference is 0.00474876, while the mean empirical advantage of item 60 is 0.00474978. Their across-run mean endpoint indices nearly balance. UCB1 allocates only 16.94% of all pulls to item 60 and about 80.77% of the last tenth to suboptimal arms. A large common bonus would not change an ordering; absolute bonus size alone is insufficient evidence.

Bernoulli variance is $p(1-p)$, small here, while canonical UCB1's Hoeffding radius uses bounded support and no explicit variance estimate. At fixed $t=10^5$, setting the bonus equal to the top gap gives $n\approx2\ln(t)/\Delta^2=1.024$ million. This is a scale illustration only, not a necessary learning threshold, convergence time, or proof that improvement cannot begin earlier.

**Evidence:** [E1](../results/data/full/E1.json), [R1], [audit diagnostics](../docs/presentation_verification.md).

## 13. Does this contradict UCB1's theoretical guarantee?

**Short answer:** No. Its logarithmic expected-regret upper bound is not a promise of the best finite-horizon constants or ranking.

**Further explanation:** For stationary independent bounded-reward arms and fixed positive gaps, Auer et al., Theorem 1, bounds expected regret by

$$8\sum_{\Delta_i>0}\frac{\ln T}{\Delta_i}+(1+\pi^2/3)\sum_i\Delta_i.$$

This is a finite-time theorem with logarithmic fixed-gap growth, not merely an asymptotic statement. It can be conservative. Neither the theorem nor our finite plots identifies an exact horizon when a particular ranking must reverse. The book's UCB theorem uses its own sub-Gaussian normalization; do not copy its constants blindly into the canonical bounded-reward formula.

**Evidence:** [R1, Theorem 1]; [R2, Chapter 7].

## 14. What can we say about behavior beyond 100,000 rounds?

**Short answer:** The displayed figures establish performance through 100,000 rounds. Longer-horizon behavior is a separate question, not a result shown here.

**Further explanation:** The UCB1 theorem supports logarithmic expected-regret upper bounds for fixed positive gaps under the stochastic model. It does not predict an exact crossover time or mean that cumulative regret decreases. To investigate learning beyond the displayed horizon, compare regret per round and allocation to the best arm, not just cumulative regret. Earlier preparation already recorded longer runs separately; do not quote those numbers as if they came from this slide or add them to the main speech. The current revision does not run any numerical experiment.

**Evidence:** The displayed [E1](../results/data/full/E1.json) has 500 runs and horizon 100,000; [R1] gives the theoretical statement. Earlier, off-slide records are retained in [additional_experiment_results.md](../docs/additional_experiment_results.md) solely as separate report material.

## 15. Why does the UCB bonus contain a logarithm?

**Short answer:** Maintaining optimism over repeated decisions requires increasingly stringent tail control; solving the exponential Hoeffding tail produces a logarithm.

**Further explanation:** A fixed-count one-sided error bounded by $e^{-2nr^2}$ can be set to $t^{-4}$. Solving gives $r=\sqrt{2\ln t/n}$. At fixed count, the bonus grows slowly with time; observing that arm raises its count and reduces its bonus. The log alone is not a complete regret proof.

**Evidence:** [R1, Fact 1 and proof of Theorem 1], [R2, Chapters 5 and 7].

## 16. Which reward law and exploration coefficient does UCB1 use?

**Short answer:** Our arms generate Bernoulli rewards in [0,1], and canonical UCB1 uses the fixed bonus $\sqrt{2\ln t/N_i}$.

**Further explanation:**

$$A_t\in\arg\max_i\{\overline X_i(t-1)+\sqrt{2\ln t/N_i(t-1)}\}.$$

All arms receive one initial pull, and ties are randomized. There is no dataset-tuned coefficient in this implementation. In the generic rule $\overline X_i+c\sqrt{\ln t/N_i}$, this means $c=\sqrt2$. The `epsilon` field in the policy dataclass is ignored by the UCB1 selection branch.

**Evidence:** [algorithms](../src/mab_project/algorithms.py), [config](../configs/experiments.json); [R1, Figure 1], [R3, Section 2.7].

## 17. How is Hoeffding connected to UCB1?

**Short answer:** It bounds underestimation of an arm's mean and motivates the optimistic square-root radius.

**Further explanation:** For the first $n$ independent rewards of an arm,

$$P(\widehat p_i-\overline X_{i,n}\ge r)\le e^{-2nr^2}.$$

Equating the right side to $t^{-4}$ gives the canonical bonus. This is a fixed-$n$ statement. Since a policy chooses a random count depending on rewards, one cannot simply condition on that count and preserve the fixed-sample law. One proof works with independent reward stacks and unions over possible counts and times. For example, at fixed time $t$, a two-sided union over $K$ arms and $n\le t$ is at most $2Kt^{-3}$, which is summable in $t$. Regret analysis additionally bounds selection of suboptimal arms. None of this makes an individual index an automatically calibrated simultaneous 95% interval.

**Evidence:** [R1, proof of Theorem 1], [R2, Chapter 7]; [local probability notes](../docs/mathematics.md).

## 18. What Beta parameters are actually used?

**Short answer:** Every arm starts from Beta(1,1); after simulated successes and failures its posterior is Beta(1+s,1+f).

**Further explanation:** With general positive prior shapes $\alpha,\beta$, the likelihood $p^s(1-p)^f$ gives

$$p\mid D\sim\operatorname{Beta}(\alpha+s,\beta+f),\qquad
\mathbb E[p\mid D]=\frac{\alpha+s}{\alpha+\beta+s+f}.$$

A success increments the first shape, a failure the second, only for the chosen arm. “Pseudo-count” describes this updating convention; shape parameters are not observed historical samples. The uniform Beta(1,1) density has exponents zero, so it is not literally a historical dataset containing one success and one failure. Beta(1,100) and Beta(1,500) were not tested.

**Evidence:** [algorithms](../src/mab_project/algorithms.py), actual E1 policy specs; [R5, Chapter 3, Algorithm 2].

## 19. Why is Thompson Sampling suitable for Bernoulli rewards?

**Short answer:** Beta posteriors update exactly from binary feedback, and sampling plausible probabilities adapts exploration to accumulated evidence.

**Further explanation:** Independently sample $\widetilde p_i$ from each Beta posterior and choose its maximum. Repeated failures lower the posterior mean; successes counterbalance them. Uncertainty generally concentrates as evidence accumulates, so arms with little posterior chance of being best are selected less often. This is not an information-gain optimization rule and does not guarantee every apparently inferior arm is immediately rejected.

For the illustrative history of 200 failures, Beta(1,201) has mean $1/202$ and tail probability $P(p>0.03)=0.97^{201}\approx0.0022$. This illustrates a scale, not an empirical trace or a confidence interval at the same coverage level as UCB. Two identical histories give identical posteriors regardless of the unknown true arm ordering.

**Evidence:** [R5, Chapter 3]; measured main cumulative best-arm allocation 89.76% and last-tenth allocation 97.96% in [E1](../results/data/full/E1.json).

## 20. Do epsilon-greedy and Thompson really intersect twice?

**Short answer:** After initialization, the saved mean curves reverse order twice, but the first is tiny and neither crossing time is known exactly.

**Further explanation:** Define $D(t)=\text{mean }R_t^{\epsilon}-\text{mean }R_t^{TS}$. Positive means Thompson is lower. Saved knots show:

- At 16, $D=+0.00016564$; at 18, $D=-0.00024137$. A straight-line interpolation gives about 16.81, not an observed exact crossing.
- At 14,882, $D=-0.056834$; at 16,167, $D=+0.881818$. A straight-line interpolation gives about 14,960, again only a plot estimate.
- There is another initialization-only sign change between 3 and 4. At 8 every arm has been pulled once, so regrets agree exactly. Different randomized initial orders explain pre-8 mean differences without any algorithmic learning difference.

For independent policy samples, an approximate pointwise difference margin is $1.96\sqrt{SE_\epsilon^2+SE_{TS}^2}$. The margins at 16/18 are about 0.000992/0.001127, larger than the differences. At the later bracket they are about 2.868/3.058, also larger. This is diagnostic, not a simultaneous confidence band or an adjusted crossing test. Exact order near those knots is uncertain.

At 1,000 rounds, cumulative optimal fractions are 25.22% for epsilon and 16.51% for Thompson; at 20,727, 59.87% versus 66.06%. These support an early-concentration/later-posterior-learning account, but do not prove the cause of each crossing. At 100k the mean regret difference is 56.03, a much clearer practical comparison. No extra intersection-specific simulation was run.

**Evidence:** actual arrays in [E1](../results/data/full/E1.json), and line interpolation in [figure code](../experiments/prepare_presentation.py). The frozen plot cannot visually resolve round 17.

## 21. Why does fixed epsilon-greedy keep accumulating regret?

**Short answer:** Its random exploration never switches off, so it continues choosing inferior arms even when its greedy ranking is correct.

**Further explanation:** After initialization, the explicit exploration component is exactly

$$\mathbb E[\Delta_{A_t}\mathbf1\{\mathrm{explore}\}\mid\mathcal H_{t-1}]
=\frac{\epsilon}{K}\sum_i\Delta_i.$$

Here epsilon 0.10 gives rate 0.000634904 expected clicks per round. The main recorded explicit-exploration regret is 63.506 of total 123.649; initialization and exploitation errors account for the rest. Once the unique optimal arm is the greedy choice, its selection probability is $1-\epsilon+\epsilon/K=0.9125$, not one. Inferior selection probability is 0.0875, not 0.10, because exploration can also pick the best arm. Decreasing epsilon uses $\min(1,cK/t)$ with $c=100$ in the secondary main comparison, and $c=10,100,1000$ in E2; arbitrary $c$ is not automatically a logarithmic guarantee.

**Evidence:** [algorithms](../src/mab_project/algorithms.py), [E1/E2](../results/data/full/E2.json), [metrics](../src/mab_project/metrics.py).

## 22. Is epsilon 0.10 universally optimal?

**Short answer:** No. It has the smallest mean among the five fixed values tested for this instance and horizon.

**Further explanation:** E2 tested 0, 0.01, 0.03, 0.10, and 0.20. Regrets are about 414.62, 260.04, 168.24, 123.28, and 156.61. There is no independent hyperparameter selection/validation split establishing general optimality. E1's separately seeded 0.10 result is 123.65, so do not replace the E2 bar with it. Small epsilon can leave exploitation errors; large epsilon pays continuing exploration cost.

**Evidence:** [E2](../results/data/full/E2.json), [configuration](../configs/experiments.json).

## 23. What is a reward gap?

**Short answer:** It is the difference between the best expected reward and a particular arm's expected reward.

**Further explanation:** $\Delta_i=\widehat p^*-\widehat p_i$. With a unique optimum, the smallest positive gap is the best-versus-second gap, 0.00474294 for items 60 and 47. Other arms have larger gaps. Changing epsilon is not changing a reward gap. In two arms, $R_T=\Delta N_{\rm sub}(T)$ separates identification difficulty from the cost of an error.

**Evidence:** [processed statistics](../data/processed/selected_arms.csv), [E3](../results/data/full/E3.json).

## 24. How can real-data reward-gap sensitivity be investigated?

**Short answer:** Keep item 60 fixed and pair it with different empirical competitors, while keeping two arms and the evaluation budget fixed.

**Further explanation:** Implemented and executed pairs are (60,47), (60,37), and (60,71), with gaps 0.004743, 0.005696, and 0.009423. Each uses 500 runs and 100k rounds per policy. UCB1's mean inferior pulls fall from about 39,295 to 30,251 as the gap grows, but regret rises from 186.37 to 285.05. Thompson's inferior pulls fall from 2,859 to 803 and regret from 13.56 to 7.56. Each competitor's Bernoulli variance also changes, so this is not a variance-fixed causal intervention. Three existing pairs suffice for this talk; all seven possible pairs were not newly executed.

**Evidence:** [gap runner](../experiments/gap_sensitivity.py), [E3](../results/data/full/E3.json), [result record](../docs/additional_experiment_results.md).

## 25. What is uncertainty in empirical CTRs?

**Short answer:** A finite historical click count estimates a population rate imperfectly; the fitted simulation probability need not equal that population rate.

**Further explanation:** Arm 71 has only five observed clicks, despite over 6,000 impressions. Main simulation treats each fitted rate as fixed, so simulation error bars cannot express calibration error. Marginal 95% Wilson intervals use $c_i,n_i$ under an independent binomial sampling model. Bootstrap refits vary the whole fitted environment. Neither corrects the initial data-dependent selection or historical temporal/user dependence.

**Evidence:** [selected statistics](../data/processed/selected_arms.csv), [statistics](../src/mab_project/statistics.py), [E4](../results/data/full/E4.json).

## 26. How is historical uncertainty different from Monte Carlo uncertainty?

**Short answer:** Historical uncertainty concerns which environment was fitted; Monte Carlo uncertainty concerns the estimated mean performance within a fixed environment.

**Further explanation:** Policy-learning uncertainty is a third layer: a learner has incomplete information about its simulated environment. E4 adds an outer historical bootstrap and inner simulations. Twenty outer vectors each receive 50 inner runs of 50k rounds for three policies. Independent 20,000-vector diagnostics summarize CTR variability and winner frequencies. Between-outer mean variation includes historical resampling and residual inner noise; do not pool 1,000 inner runs as 1,000 historical samples.

An interval for the average over 20 bootstrap-world means quantifies Monte Carlo estimation of that conditional bootstrap average. It is not automatically a population confidence interval for real-world regret. The outer distribution is a sensitivity description under the bootstrap assumptions.

**Evidence:** [uncertainty implementation](../experiments/uncertainty_analysis.py), [E4](../results/data/full/E4.json).

## 27. What do the black error bars represent?

**Short answer:** Approximate 95% confidence intervals for mean cumulative pseudo-regret across 500 independent runs, conditional on the fitted CTRs.

**Further explanation:** They are $\overline R\pm t_{0.975,499}s_R/\sqrt{500}$, with sample SD using `ddof=1` and critical value 1.964729391. Current intervals are symmetric. The plotting code correctly passes separate lower and upper errors. They are not individual-run prediction intervals, SD bars, gaps, or historical CTR intervals. Main-curve shading uses the same mean-interval method at each checkpoint and is pointwise, not simultaneous. These are approximate t/CLT intervals; skewed outcomes can affect coverage.

**Evidence:** [statistics](../src/mab_project/statistics.py), [presentation figure preparation](../experiments/prepare_presentation.py), saved E1/E2 standard errors and endpoints.

## 28. What are the main limitations?

**Short answer:** Results concern selected, fitted stationary Bernoulli arms. They omit context, dependence, changing preferences, purchases, and live deployment.

**Further explanation:** There are only 5–58 clicks per selected item. Selection uses the same observations used for calibration. Independent binomial intervals and arm-wise bootstrapping do not fix selection, temporal/user dependence, or nonstationarity. Only Beta(1,1) was tested. Main comparisons use one selected environment, one main horizon, and independent algorithm streams. Replications quantify simulation variability, not universal generalization.

**Evidence:** [preprocessing](../src/mab_project/preprocessing.py), [configuration](../configs/experiments.json), [research plan](../docs/research_plan.md).

## 29. Which follow-up analyses are completed?

**Short answer:** E3's three real-data pair comparisons and E4's Wilson/bootstrap sensitivity are implemented and executed; the wider project already contains them.

**Further explanation:** Earlier preparation contains separate longer-horizon records, which are outside the current 100,000-round talk. This script revision executes no experiment. Alternate eight-arm OBD sets, transformed OBD gap vectors, block/user bootstrap, replay, and formal temporal stability tests remain proposed or unimplemented. Daily descriptive CSVs exist but do not prove stationarity. Archived synthetic experiments belong to a superseded project stage, not the current OBD evidence.

**Evidence:** [E3/E4 and new-result status](../docs/additional_experiment_results.md), [current plan](../docs/research_plan.md).

## 30. Is Thompson Sampling universally superior to UCB1?

**Short answer:** No. It has lower measured mean regret here, under these fitted rates, priors, initialization, and finite horizons.

**Further explanation:** The result suggests that using the Bernoulli likelihood helps in this instance relative to canonical distribution-free optimism. It does not compare every UCB variant, prior, instance, objective, or deployment setting. Neither a finite empirical ranking nor a loose upper bound is a universal ordering theorem. Both successes and failures have theoretical and empirical context [R5].

**Evidence:** [E1](../results/data/full/E1.json), [additional results](../docs/additional_experiment_results.md); [R1, R5].

## 31. Why does Random have regret 635 while epsilon zero has about 415?

**Short answer:** Epsilon zero is greedy, not Random. Random corresponds to epsilon one after the common initialization.

**Further explanation:** Uniform selection has expected pseudo-regret $T(\widehat p^*-\frac18\sum_i\widehat p_i)=634.903832$ at 100k, including balanced initialization. Pure greedy uses feedback and can perform better on average, but can commit to a wrong early estimate. E2's epsilon-zero mean is 414.618, with SD 325.673; its failures are variable across runs. The metric, environment, horizon, and replication count agree across slides.

**Evidence:** [existing text explanation](random_vs_epsilon_zero_explanation.txt), [E1](../results/data/full/E1.json), [E2](../results/data/full/E2.json).

## 32. Could we use a synthetic transformation to vary gaps?

**Short answer:** Yes, as a clearly labeled supplementary synthetic design, not as directly observed CTRs. It is not executed in the current OBD project.

**Further explanation:** $p_i^{(\lambda)}=\widehat p^*-\lambda(\widehat p^*-\widehat p_i)$ scales gaps to $\lambda\Delta_i$. For $0<\lambda<1$ gaps shrink, and at one the original vector is recovered. Zero gives all ties. Larger lambda widens gaps only while probabilities remain in [0,1], requiring $\lambda\le\widehat p^*/\max_i\Delta_i$ for nonnegative lambda with positive gaps. Bernoulli variances change too. This does not isolate gap while fixing variance.

**Evidence:** mathematical deduction and [current scope](../docs/research_plan.md); no transformed-OBD result is claimed.

## 33. Could we keep eight arms using other real products?

**Short answer:** Yes. Construct reproducible eight-item sets from the same logging/campaign/position pool with adequate counts and comparable best rates.

**Further explanation:** Where possible keep the best fitted item and vary its seven inferior competitors, preserving K=8 and the budget. This stays empirically calibrated but changes the whole gap vector, variances, and possibly estimation precision. A broad overall CTR range does not imply a large top-two gap. Selection rules must be documented and selection effects acknowledged. This alternative is proposed, not implemented; do not imply the selected eight arms were changed.

**Evidence:** mathematical experimental-design proposal, using the verified 80-item pool; not a saved experiment.

## References consulted for these explanations

**R1.** Auer, Cesa-Bianchi and Fischer (2002), *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning 47, 235–256. [DOI](https://doi.org/10.1023/A:1013689704352); [primary paper copy](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Auer%2Bal:2002.pdf). Theorem 1 and Figure 1 are on journal p. 237; Fact 1 and its use in the proof are on pp. 242–243. The bound concerns the canonical bounded-reward policy, not a tuned variant.

**R2.** Lattimore and Szepesvári (2020), *Bandit Algorithms*. [Author-hosted book](https://tor-lattimore.com/downloads/book/book.pdf). Chapter 4, Lemma 4.5 for expected-regret decomposition; Chapter 5 for concentration; Chapter 7 for optimism and the need to handle random counts. Theorem 7.1 uses the book's UCB normalization, not exactly the constants of R1.

**R3.** Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, second edition, Chapter 2: action values, epsilon-greedy, and Section 2.7's generic UCB parameterization. [Publisher](https://mitpress.mit.edu/9780262039246/reinforcement-learning/). The project proposal and supplied chapter are the starting pedagogical sources.

**R4.** ZOZO's [release documentation](https://research.zozo.com/data.html), the authors' [OBD README](https://github.com/st-tech/zr-obp/blob/master/obd/README.md), and [Hugging Face file](https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv). Dataset authors: Yuta Saito, Shunsuke Aihara, Megumi Matsutani, Yusuke Narita, [arXiv:2008.07146](https://arxiv.org/abs/2008.07146). The release page and repository use different historical titles for that arXiv record; identify it by authors and ID rather than inventing a new citation.

**R5.** Russo, Van Roy, Kazerouni, Osband and Wen (2018), *A Tutorial on Thompson Sampling*, Foundations and Trends in Machine Learning 11(1), 1–96. [Open text](https://arxiv.org/html/1707.02038), Chapter 3 and Algorithm 2 for Beta–Bernoulli Thompson Sampling; Chapter 6.1 for the separate issue of informative priors. The current online arXiv text is a later revision; the primary Bernoulli update agrees with the implemented model.

**R6.** Bubeck and Cesa-Bianchi (2012), *Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems*, Foundations and Trends in Machine Learning 5(1), 1–122. [arXiv](https://arxiv.org/abs/1204.5721), Section 2.2 as retained background on stochastic UCB analysis. It does not supply empirical claims about our dataset.

`AnswersFromGemini.md` informs the teaching approach, not the authority for the theorem or the numerical results. Specific corrections are recorded in [the scientific audit](../docs/presentation_verification.md).
