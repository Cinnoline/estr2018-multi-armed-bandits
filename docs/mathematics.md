# Compact probability notes

These notes support the implementation and preliminary talk. They are not a final report.

## Two probability layers

Historical counts estimate CTR: $\widehat p_i=s_i/n_i$, with an approximate plug-in standard error $\sqrt{\widehat p_i(1-\widehat p_i)/n_i}$. Wilson 95% intervals are marginal repeated-sampling intervals under an i.i.d. Bernoulli observation model. Their coverage is not a Bayesian probability for a fixed true CTR, not simultaneous over all items, and not corrected for selecting items using the same data. Real user/time dependence can further weaken that model.

The simulation then **fixes** this fitted vector and generates fresh independent rewards $Y_t\mid H_{t-1},A_t=i\sim\operatorname{Bernoulli}(\widehat p_i)$. Conditional on the fitted environment, $E[Y_t\mid H_{t-1},A_t]=\widehat p_{A_t}$ and $E[Y_t]=\sum_i\widehat p_iP(A_t=i)$. Simulated standard errors across runs do not include historical estimation uncertainty.

Resampling a historical binary arm independently with replacement gives exactly Bernoulli($\widehat p_i$), so the simulation has no horizon restriction from the historical sample size. It is not historical replay or online deployment.

## Pseudo-regret

With $\widehat p^*=\max_i\widehat p_i$ and $\Delta_i=\widehat p^*-\widehat p_i$,

$$R_T=\sum_{t=1}^T(\widehat p^*-\widehat p_{A_t})=\sum_i\Delta_iN_i(T),\qquad E[R_T]=\sum_i\Delta_iE[N_i(T)].$$

This random variable depends on choices rather than realized reward noise. Realization-based loss $T\widehat p^*-\sum_tY_t$ can be negative; its expectation equals expected pseudo-regret by total expectation. The simulator independently checks both time-based and count-based pseudo-regret.

Uniform selection has $E[R_T]=T\sum_i\Delta_i/K$, including balanced initial coverage. Fixed epsilon exploration alone contributes $\epsilon\sum_i\Delta_i/K$ in each post-initialization round, so any positive inferior gap and fixed epsilon > 0 imply a linear expected-regret lower bound. For a unique optimal arm, once greedy decisions are correct, optimal selection tends to $1-\epsilon+\epsilon/K$. Greedy with epsilon zero can retain a mistaken early ranking. A decreasing schedule $\epsilon_t=\min(1,cK/t)$ can reduce continued exploration costs, but arbitrary c is not a logarithmic-regret guarantee.

The saved `exploration_pulls` and `exploration_regret` diagnostics specifically count the explicit random branch of epsilon-greedy after initialization. Their zero values for UCB1 or Thompson Sampling do not mean those policies never explore; they have different exploration mechanisms.

## Hoeffding and adaptive confidence exploration

For the first n independent bounded reward-stack observations from an arm,

$$P(|\bar X_{i,n}-\widehat p_i|\geq r)\leq 2e^{-2nr^2},\qquad r(n,\delta)=\sqrt{\ln(2/\delta)/(2n)}.$$

One-sided failure $e^{-2nr^2}=t^{-4}$ gives $r=\sqrt{2\ln(t)/n}$, the canonical UCB1 bonus. The policy uses n equal to the count **before** time t. A count chosen adaptively is random: conditioning on that count does not preserve a fixed-n concentration law automatically. Instead, union over possible reward-stack counts. At fixed t, unioning two-sided errors over K arms and n <= t gives at most $2Kt^{-3}$; a further union over time is summable. This is not automatically a 95% simultaneous confidence statement.

For comparison, $r_{all}(n,\delta)=\sqrt{\ln(\pi^2Kn^2/(3\delta))/(2n)}$ covers all arms and all n with failure at most delta, by summing $6\delta/(\pi^2Kn^2)$. This explanatory radius is not substituted for canonical UCB1 in the code.

For stationary independent rewards in [0,1], Auer et al. (2002), Theorem 1, gives

$$E[R_T]\leq8\sum_{\Delta_i>0}\frac{\ln T}{\Delta_i}+(1+\pi^2/3)\sum_i\Delta_i.$$

This is a fixed-positive-gap logarithmic upper bound, not a finite-horizon ranking prediction. At the OBD CTR scale, distribution-free bonuses can dwarf differences in means. A sufficient two-arm fixed-sample discrimination scaling is $n\geq(2/\Delta^2)\ln(4/\delta)$ per arm. It explains difficulty qualitatively and is not a tight estimate of actual bandit stopping time. Changing the competitor in E3 also changes variance, so the experiment is not a pure gap intervention.

## Beta-Bernoulli inference

For independent priors $p_i\sim\mathrm{Beta}(\alpha_i,\beta_i)$, multiplying by the likelihood $p_i^{s_i}(1-p_i)^{f_i}$ gives

$$p_i\mid H_t\sim\mathrm{Beta}(\alpha_i+s_i,\beta_i+f_i).$$

Thompson Sampling samples one plausible **mean probability** from each posterior, selects the largest, and updates only the chosen arm. It does not sample a posterior expectation or the next binary reward. Beta(1,1) is uniform on [0,1], a diffuse prior relative to rare clicks. These posteriors are algorithmic beliefs, not historical CTR Wilson intervals. Adaptive choices add no parameter-dependent likelihood factor when the selection policy is known given the history. Fixed-environment Monte Carlo evaluation is not Bayesian regret averaged over a prior on worlds.

## Monte Carlo and nested bootstrap

For M independent run outcomes Z, use $\bar Z\pm t_{M-1,.975}s/\sqrt M$. These are pointwise approximate mean-performance intervals. They are not simultaneous bands and can have imperfect coverage under skewness. Quantiles and failure tails are retained. Window-averaged optimal selection averages the indicator over a disjoint time window within each run, then across runs. Cumulative optimal selection averages through t; the final window is the last 10%.

E4 uses an explicit outer/inner design. The exact within-arm binary nonparametric bootstrap is $s_i^*\sim\mathrm{Binomial}(n_i,\widehat p_i)$, $p_i^*=s_i^*/n_i$. Each outer vector receives independent inner simulations for each policy. Conditional inner-run standard errors and the distribution of outer conditional means are stored separately. Outer means still include finite inner Monte Carlo error. Outer bootstrap best-frequency is not a posterior probability or a selection-adjusted confidence guarantee. This exercise conditions on the already chosen eight arms and does not redo the original selection.

Sources and dataset provenance: [sources.md](sources.md).
