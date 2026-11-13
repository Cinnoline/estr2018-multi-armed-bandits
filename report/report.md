# Multi-Armed Bandits: Exploration, Exploitation, and Regret

ESTR2018: Probability for Engineers. **Team names and student IDs must be filled in before submission.**

## Abstract

We investigate how statistical uncertainty influences exploration in stationary Bernoulli bandits. Five policies represent uniform selection, fixed and decreasing exploration, frequentist optimism, and Bayesian posterior sampling. We execute six controlled experiments with 512 independent replications per bandit configuration and a separate fixed-sample concentration experiment. In the main four-arm instance, Thompson Sampling produces mean cumulative pseudo-regret 49.10 at 30,000 rounds, compared with 263.33 for UCB1 and 480.44 for fixed epsilon 0.10. Decreasing exploration produces lower mean regret than UCB1 but much greater variability across runs. Reducing the top reward gap makes optimal-arm identification harder, yet finite-horizon regret need not increase because every error becomes cheaper. Direct comparison with exact binomial tails shows that Hoeffding bounds capture concentration while remaining conservative. These observations connect probability estimation, adaptive decisions, and regret without treating finite simulations as proofs of asymptotic guarantees.

## 1. Motivation and research questions

An online system selecting among alternatives must earn reward while learning from the choices it actually makes. A Bernoulli bandit models binary feedback, such as a click, without adding state transitions. Following the proposal, epsilon-greedy and UCB1 remain central [1-4]. Thompson Sampling adds a direct application of Bayesian conditioning [5].

We organize the investigation around three questions:

1. **Strategies and horizons:** How do persistent random exploration, decreasing exploration, confidence optimism, and posterior sampling affect early reward and later regret?
2. **Problem difficulty:** How do small reward gaps and additional inferior arms affect identification and cumulative opportunity cost?
3. **Uncertainty:** What do sample concentration and posterior inference explain about the algorithms, and where do fixed-sample probability statements require care under adaptivity?

The [research plan](../docs/research_plan.md) records the audit and scope decisions. The original proposal and preliminary notebook remain unchanged. The final [guided notebook](../notebooks/experiments.ipynb) and [reusable modules](../src/mab_project/) implement the investigation.

## 2. Problem formulation

For each arm i, imagine an infinite reward stack $X_{i,s}\sim\operatorname{Bernoulli}(\mu_i)$, with all stack entries independent. The parameter vector is fixed throughout an experiment. Thus each arm is stationary and its successive rewards are i.i.d. The learner observes only the next reward from the selected stack. Actions can depend on past actions and observed rewards but cannot inspect future draws or the true means.

Let $A_t$ be the selected arm and $Y_t=X_{A_t,N_{A_t}(t)}$ the observed reward. Define

$$\mu^*=\max_i\mu_i,\quad \mathcal A^*=\{i:\mu_i=\mu^*\},\quad\Delta_i=\mu^*-\mu_i,$$

$$N_i(t)=\sum_{u=1}^t\mathbf1\{A_u=i\},\qquad
\widehat\mu_{i,n}=\frac1n\sum_{s=1}^n X_{i,s}.$$

An observed $Y_t$ is 0 or 1; its conditional expectation is a probability. If $\mathcal H_{t-1}$ denotes past information, including any information used to randomize the next action, then

$$\mathbb E[Y_t\mid\mathcal H_{t-1},A_t]=\mu_{A_t},\qquad
\mathbb E[Y_t]=\sum_i\mu_i\Pr(A_t=i).$$

The first equality uses fresh reward independence. The second uses the law of total expectation. Adaptive action counts are random even when the selection rule is deterministic given its history.

### Regret definitions

For one run, cumulative pseudo-regret is

$$R_T=\sum_{t=1}^T(\mu^*-\mu_{A_t})=\sum_i\Delta_i N_i(T).$$

This is a random nonnegative quantity because the actions are random. Its expectation is $\mathbb E[R_T]=\sum_i\Delta_i\mathbb E[N_i(T)]$ [2]. The simulator checks the equality between the time-sum and count-based calculations in every experiment.

Reward-realization-based loss is $L_T=T\mu^*-\sum_tY_t$. This can be negative after a lucky run. It obeys

$$L_T=R_T-\sum_t(Y_t-\mu_{A_t}),\qquad \mathbb E[L_T]=\mathbb E[R_T].$$

The equality of expectations does not make the two random metrics identical. We plot pseudo-regret so random rewards do not obscure which actions the policy selected. The true means are available to evaluation code only.

## 3. Probability foundations

### Fixed-sample concentration

For independent observations in $[0,1]$ with a common mean $\mu$, Hoeffding gives

$$\Pr(|\widehat\mu_n-\mu|\geq\eta)\leq 2e^{-2n\eta^2}.$$

For a fixed n and chosen failure probability delta, solving for eta gives

$$r(n,\delta)=\sqrt{\frac{\ln(2/\delta)}{2n}}.$$

With probability at least $1-\delta$, the true mean lies within this radius of the sample mean. This is a repeated-sampling statement, not a posterior probability that a fixed parameter lies in an observed interval. To make both arms' estimation errors less than gap/2 at one fixed sample size, a union bound gives the sufficient condition $n\geq (2/\Delta^2)\ln(4/\delta)$. This is a sufficient identification scaling, not an exact bandit sample complexity.

### From Hoeffding to UCB1

The one-sided bound is $\Pr(\mu_i-\widehat\mu_{i,n}\geq r)\leq e^{-2nr^2}$. Setting its right-hand side to $t^{-4}$ for fixed t and n gives $r=\sqrt{2\ln(t)/n}$. UCB1 uses this optimistic bonus at the number of observations available immediately before round t [3]:

$$A_t\in\arg\max_i\left\{\widehat\mu_{i,N_i(t-1)}+\sqrt{\frac{2\ln t}{N_i(t-1)}}\right\}.$$

The coefficient is canonical: Sutton and Barto's generic expression $\widehat\mu+c\sqrt{\ln(t)/N}$ equals UCB1 for $c=\sqrt2$. We do not retune this coefficient or label a modified rule as canonical UCB1.

### Adaptive counts and simultaneous statements

One cannot condition on the data-dependent event $N_i(t-1)=n$ and automatically assume the observed sample mean retains its unconditional fixed-n concentration law. Instead, work with each arm's pre-generated i.i.d. stack and union over all possible counts. For example, at a fixed t the chance of any two-sided violation of the canonical radius over K arms and counts $1\leq n\leq t$ is at most $2Kt^{-3}$. Unioning this again over times after a chosen start gives a summable failure bound; it is not an arbitrary 95% simultaneous guarantee from the index alone.

For an explicit confidence level valid over all arms and all sample sizes, use a different radius

$$r_{\mathrm{all}}(n,\delta)=\sqrt{\frac{\ln(\pi^2 K n^2/(3\delta))}{2n}}.$$

Each two-sided failure probability is at most $6\delta/(\pi^2Kn^2)$. Summing over i and n gives total failure probability at most delta. This event remains valid at adaptively selected counts because it already covers every possible count. We explain this construction but implement the original UCB1 index.

### Bayesian posterior inference

Use independent priors $\mu_i\sim\operatorname{Beta}(\alpha_i,\beta_i)$. Given $s_i$ successes and $f_i$ failures, the likelihood contributes $\mu_i^{s_i}(1-\mu_i)^{f_i}$. Multiplication by the prior and normalization yield

$$\mu_i\mid\text{history}\sim\operatorname{Beta}(\alpha_i+s_i,\beta_i+f_i).$$

The posterior mean is $(\alpha_i+s_i)/(\alpha_i+\beta_i+N_i)$ and variance is $ab/[(a+b)^2(a+b+1)]$ with $a=\alpha_i+s_i,b=\beta_i+f_i$. Thompson Sampling draws one probability from each posterior and selects its maximum [5]. It samples plausible **means**, not the next binary reward. The probability that arm i wins these posterior draws equals its posterior probability of being best under the model. Adaptive selection does not invalidate this likelihood update: the policy's action probabilities, conditional on the observed history, add no parameter-dependent likelihood factor.

Our main prior is Beta(1,1). Environments in the experiments have fixed means rather than means drawn from this prior, so our performance estimates are frequentist across-run evaluations of a Bayesian policy, not Bayesian regret averaged over an instance prior.

## 4. Algorithms and regret intuition

Every policy receives one observation from each arm in a random initial order, and empirical ties break uniformly. This matches UCB1's initialization and standardizes initial coverage; the other policies are evaluated with that explicit initialization convention.

- **Random:** choose uniformly after initialization. Exactly $\mathbb E[R_T]=T K^{-1}\sum_i\Delta_i$, also under the balanced initialization.
- **Fixed epsilon:** with probability epsilon choose uniformly from all arms, including the greedy one; otherwise select a largest empirical mean. For fixed epsilon > 0 and at least one positive gap, each post-initialization round contributes expected exploration regret $\epsilon K^{-1}\sum_i\Delta_i$. Thus expected regret has a linear lower bound. Once the correct arm dominates greedy decisions, this term explains the long-run slope.
- **Decreasing epsilon:** use $\epsilon_t=\min(1,cK/t)$ with default c=10. Exploration costs can shrink, but early misranking may persist for many rounds. A 1/t schedule alone does not imply logarithmic regret for every gap and coefficient. Too small c provides insufficient evidence over a finite horizon.
- **UCB1:** select the largest Hoeffding index. For independent stationary bounded rewards, the original finite-time theorem gives $\mathbb E[R_T]\leq 8\sum_{\Delta_i>0}\ln(T)/\Delta_i+(1+\pi^2/3)\sum_i\Delta_i$ [3]. Fixed positive gaps give logarithmic growth in T; the constants increase as gaps shrink. The theorem is an upper bound, not a prediction that UCB1 beats every alternative at every finite T.
- **Thompson Sampling:** select the largest independent Beta posterior draw and update the chosen posterior. Posterior spread supplies randomized exploration. We compare its finite-instance performance without reproducing a general regret theorem or claiming universal dominance.

## 5. Experimental methodology

We execute 52 bandit policy/configuration combinations: 5 main, 20 gap, 20 arm-count, and 7 parameter combinations. Each uses 512 independent replications. The main horizon is 30,000; supplementary bandit studies use 15,000. The master seed is 20182760. SHA-256 of a stable experiment and algorithm identifier creates an order-independent seed, then separate generators drive policy randomization and reward noise. Algorithms use independent streams and are not treated as paired observations. Rows of the simulator batch are independent runs; columns are arms. Time remains sequential.

Only checkpoint summaries and final per-replication regret/counts are saved. All plots come from [executed records](../results/final/experiments.json); [CSV summaries](../results/final/summary.csv) support numerical inspection. Disjoint blocks estimate window-averaged per-round optimal choice probability. The cumulative optimal fraction is stored separately. The final 10% metric averages a run's choices over the last tenth of its horizon.

For replication outcomes $Z_1,\ldots,Z_M$, we report $\bar Z$, sample standard deviation s, standard error $s/\sqrt M$, and pointwise approximate 95% Student-t intervals $\bar Z\pm t_{M-1,0.975}s/\sqrt M$. These are Monte Carlo uncertainty intervals for the mean performance, distinct from UCB's internal confidence indices. They assume independent replications and rely on an approximate normal sampling distribution of the mean; skewed regret distributions can weaken coverage. We report quantiles for this reason. Intervals at different times are correlated, are not simultaneous bands, and have no multiple-comparison correction. We make no formal significance claims.

The concentration experiment uses 100,000 new binomial counts at each fixed n. We use inclusive $|\widehat\mu_n-0.5|\geq0.1$, with a small numerical tolerance at decimal boundaries. Exact probabilities sum the binomial probability mass over the same event. Empirical probabilities have 95% Wilson score intervals, which remain informative when no deviations occur.

## 6. Results

### Main comparison and horizon

Means are (0.6,0.5,0.4,0.3), with one optimal arm. At T=30,000:

| Policy | Mean pseudo-regret (95% MC interval) | Mean observed reward | Optimal fraction, final 10% |
| --- | ---: | ---: | ---: |
| Random | 4501.41 [4499.66, 4503.16] | 0.45015 | 0.2502 |
| Fixed epsilon=0.10 | 480.44 [474.93, 485.95] | 0.58416 | 0.9251 |
| Decreasing epsilon, c=10 | 116.18 [82.16, 150.21] | 0.59610 | 0.9843 |
| UCB1 | 263.33 [260.32, 266.34] | 0.59119 | 0.9832 |
| Thompson Sampling | 49.10 [47.14, 51.06] | 0.59819 | 0.9982 |

![Main regret](../figures/final/main_regret.png)

The random baseline agrees with its analytic expectation 4500. Thompson Sampling has the lowest mean regret on this instance. UCB1's conservative bonus spends more pulls on inferior arms. Its theorem remains valid and does not promise better constants than a Bayesian competitor. Decreasing epsilon outperforms UCB1 in mean regret but is substantially less stable: its across-run standard deviation is 391.86 versus 34.67 for UCB1, and its median regret is only 47.65. Rare poor-learning runs substantially raise its mean. A mean alone hides this behavior.

![Reward and optimal selection](../figures/final/learning_metrics.png)

Fixed epsilon's final optimal fraction is close to $1-\epsilon+\epsilon/K=0.925$. Its unavoidable exploration regret slope is $\epsilon\sum_i\Delta_i/K=0.015$, or about 450 over 30,000 rounds before initial learning costs. Mean regret rises from 179.89 at 10,000 to 480.44 at 30,000, consistent with this slope. The UCB1 versus fixed-epsilon ranking changes: at 500 rounds their mean regrets are 40.82 and 23.63; at 30,000 they are 263.33 and 480.44. TS remains below both at these checkpoints.

![Horizon normalization](../figures/final/horizon_sensitivity.png)

Normalizing by T or log T helps interpret growth but cannot prove an asymptotic rate. There is no log-log regression offered as a theorem. In particular, a slow-growing curve over 30,000 rounds is not proof of logarithmic expected regret.

![Arm selections](../figures/final/arm_allocation.png)

### Reward-gap sensitivity: identification and loss differ

Two-arm means are (0.5 + gap/2, 0.5 - gap/2). This keeps the center fixed and avoids adding unrelated arms. The two Bernoulli variances are equal within each instance, although their common value changes slightly as the gap changes.

![Gap sensitivity](../figures/final/gap_sensitivity.png)

At gap 0.02, UCB1's final-window optimal fraction is 0.7401 and TS's is 0.9129. At gap 0.20 these rise to 0.9941 and 0.9994. This supports the identification-difficulty interpretation of concentration: more samples are needed when arm means are close.

However, UCB1's regrets across gaps 0.02, 0.05, 0.10, 0.20 are 95.32, 122.54, 100.52, 68.90. They are not monotone. For a two-arm instance, $R_T=\Delta N_{\mathrm{sub}}(T)$. Shrinking delta increases the tendency to choose the wrong arm but decreases the penalty per such choice. Both factors matter. In the small-gap instance, fixed epsilon 0.10 even has lower mean regret than canonical UCB1, illustrating dependence on the environment and horizon.

### Exploration parameters

![Parameters](../figures/final/parameter_sensitivity.png)

At T=15,000 on the main instance, fixed epsilons 0.01, 0.03, 0.10, and 0.30 yield mean regrets 253.38, 149.05, 253.04, and 685.30. Very small exploration can prolong erroneous early rankings; large exploration wastes reward after learning. The intermediate value 0.03 performs best among these tested choices on this one instance and horizon. It is not a universally optimal setting or a held-out tuning result.

Decreasing coefficients c=1,10,50 yield 325.44, 85.39, and 162.02. Reducing exploration too fast can cost more than a moderately exploratory schedule. Large c sustains exploration longer. Since the schedule is cK/t, changing K also changes the schedule's exploration budget by design; the arm-count study includes this feature rather than claiming a policy-independent cost of K.

### Fixed-sample Hoeffding experiment

![Hoeffding concentration](../figures/final/hoeffding_concentration.png)

For n=100, the measured deviation probability is 0.05634, the exact binomial probability is 0.05689, and the Hoeffding upper bound is 0.27067. At n=200 these are 0.00577, 0.00569, and 0.03663. Concentration improves, while the bound remains conservative. This helps explain why canonical UCB1 can spend substantial time exploring even when more specialized probabilistic information would support stronger discrimination.

At n=500 we observe zero deviations in 100,000 replications. This does not imply a zero event probability: the exact probability is about $8.94\times10^{-6}$ and the Wilson upper endpoint is about $3.84\times10^{-5}$. The Hoeffding upper bound is about $9.08\times10^{-5}$. This experiment uses fixed-size i.i.d. samples, not adaptive bandit samples, so it directly checks the fixed-n statement only.

### Number of arms

Means are (0.6,0.5,...,0.5) for K=2,4,8,16. The best reward and each inferior arm's gap stay fixed. Additional inferior arms are separate unknown distributions even though their means happen to match; the learner is not told this structure.

![Number of arms](../figures/final/number_of_arms.png)

UCB1's mean regret grows from 100.61 at K=2 to 1052.49 at K=16. TS grows from 21.53 to 295.65. Extra uncertain alternatives require more samples and can crowd out exploitation. This finite-horizon result agrees with the gap-dependent upper bound's sum over inferior arms, without establishing an exact linear law in K. At K=16 the decreasing policy's mean regret is 254.00, below TS's 295.65. Thus even the observed mean ranking is not universal across the controlled families.

## 7. Discussion

Probability enters the project in three distinct roles. First, sample means estimate unknown reward probabilities. Second, concentration bounds translate sampling effort into limits on estimation error and motivate optimistic exploration. Third, Bayesian updating maintains distributions over plausible means and uses posterior uncertainty to randomize action choices. These roles lead to different finite-horizon behaviors.

Two separate uncertainties must not be confused. UCB's bonus concerns uncertainty about an arm mean inside one learning run. Our plotted intervals concern uncertainty in the estimated average performance across independent runs. Neither is an exact finite-sample guarantee that a particular realized regret curve will stay inside the plot's band.

The main result is not simply that one curve lies below another. The gap study exposes the distinction between identification and opportunity cost; the parameter study exposes the risk of rapidly reducing exploration; the concentration study exposes conservatism in a valid distribution-free guarantee. Together these explain why a theoretically sound policy can have higher finite-horizon regret than another policy in a particular environment.

## 8. Limitations

- We examine a small family of stationary independent Bernoulli environments. We do not model context, delayed feedback, nonstationarity, or changing action sets.
- The 512-run intervals are approximate and pointwise. Rare failures in decreasing-epsilon runs may remain poorly resolved; heavy skew motivates caution and the retained per-run results.
- We do not prove a regret theorem for the chosen decreasing schedule, or use simulations to prove UCB1's asymptotic rate.
- The Beta(1,1) prior is fixed. A systematic prior-misspecification study is outside scope. The fixed-mean evaluations are not Bayesian regret.
- Symmetric two-arm gap changes slightly alter Bernoulli variance. The arm-count family isolates individual gaps but increasing K necessarily increases the number of inferior alternatives. It also increases cK/t for decreasing epsilon.
- Parameter selection and evaluation use the same instance. We describe sensitivity, not generalized hyperparameter optimization.
- Exact reproducibility depends on compatible dependency versions and unchanged code/configuration. Cross-version random generator implementations can change draws.

## 9. Conclusion

The investigation connects sequential decisions with empirical estimation, concentration, and Bayesian inference. Thompson Sampling performs strongly on the main instance, while UCB1 supplies a transparent Hoeffding-based guarantee. The main ranking changes with horizon and environment. Small gaps make identifying the optimal arm harder but do not impose monotone finite-horizon regret. Controlled simulation is most informative when interpreted alongside these mathematical distinctions.

## References

1. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, second edition. MIT Press, 2018. [Publisher](https://mitpress.mit.edu/9780262039246/reinforcement-learning/), Chapter 2.
2. T. Lattimore and C. Szepesvari. *Bandit Algorithms*. Cambridge University Press, 2020. [Free online edition](https://tor-lattimore.com/downloads/book/book.pdf), Chapters 4, 5, and 7.
3. P. Auer, N. Cesa-Bianchi, and P. Fischer. Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning* 47:235-256, 2002. [DOI](https://doi.org/10.1023/A:1013689704352).
4. S. Bubeck and N. Cesa-Bianchi. Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems. *Foundations and Trends in Machine Learning* 5(1):1-122, 2012. [Open version](https://arxiv.org/abs/1204.5721).
5. D. J. Russo, B. Van Roy, A. Kazerouni, I. Osband, and Z. Wen. A Tutorial on Thompson Sampling. *Foundations and Trends in Machine Learning* 11(1):1-96, 2018. [Open version](https://arxiv.org/abs/1707.02038).

See [source provenance](../docs/sources.md) and [verification record](../docs/verification.md) for scope and checks.
