# Research design and changes from the proposal

The original proposal and original `bandit_experiments.ipynb` remain at the repository root. They motivate the project; the final implementation lives in `src/` and `notebooks/experiments.ipynb`.

## Initial audit

The demonstration correctly implements empirical averages and the canonical UCB1 bonus. However, it labels a cumulative optimal-action fraction as a per-round optimal-action probability, reports only means, mixes policy and reward randomness in one stream, and provides no correctness tests. It studies one instance and two algorithms. These are limitations of a preliminary demonstration, rather than evidence about relative algorithm performance. The new code separates reward and policy generators, labels both optimal-action metrics precisely, reports across-run uncertainty, and tests tractable cases.

## Questions

1. **Exploration and horizon:** How do uniform exploration, confidence optimism, and posterior sampling trade early reward against later regret? Fixed and decreasing epsilon distinguish continuing exploration costs from premature exploitation.
2. **Difficulty:** What changes when the top gap shrinks or more inferior alternatives are added? Report both regret and optimal-arm selection because a smaller loss per error can conceal harder identification.
3. **Uncertainty:** How does fixed-sample concentration support confidence exploration, and how does it differ from posterior uncertainty? A direct concentration experiment ties the policy comparison to probability.

## Six controlled experiments

- Main: means (0.6, 0.5, 0.4, 0.3), five policies, 512 replications, 30,000 rounds.
- Gap: two arms with means (0.5 + gap/2, 0.5 - gap/2), gaps 0.02, 0.05, 0.10, 0.20. The center remains 0.5 and the two variances match within each instance; their common variance changes slightly with the gap.
- Parameters: fixed epsilon 0.01, 0.03, 0.10, 0.30 and decreasing epsilon min(1,cK/t), c=1,10,50. This is a sensitivity study, not independent tuning and validation.
- Horizon: use checkpoints of the same main trajectories. Decisions do not depend on a known horizon. Comparisons across horizons are correlated descriptions of learning, not independent hypothesis tests.
- Concentration: 100,000 independently generated binomial counts at each fixed sample size, mean 0.5, deviation threshold 0.1. Compare empirical tails, exact binomial probabilities, and Hoeffding. A binomial count is exactly the sum of n i.i.d. Bernoulli draws.
- Arms: K=2,4,8,16, means (0.6,0.5,...,0.5). Every inferior arm has gap 0.1 regardless of K. Adding arms increases the number of uncertain alternatives without changing any individual inferior arm's difficulty.

All supplementary bandit studies use 15,000 rounds and 512 replications. Quick mode reduces computation and writes separate output, never overwriting final results. Seeds derive from a master seed and a stable experiment/policy identifier. Different algorithms use independent streams. This intentionally avoids an undocumented common-random-number coupling or paired statistical test.

Every policy samples each arm once in a randomized initial order. This standardizes initial information, matches UCB1's initialization, and changes the other policies only by a bounded initial cost. The simulator vectorizes independent replications, preserving sequential time dependence. The environment never exposes the true means to a policy.

## Scope and reporting

The four-page report and six-slide talk emphasize strategy/horizon, gap versus identification, and concentration. Parameter and K studies appear fully in the notebook and Markdown report. We do not add nonstationarity because it changes the assumptions supporting the guarantees. We do not add a UCB coefficient sweep because it would dilute the canonical Hoeffding comparison. We make no claim of general Thompson Sampling dominance or asymptotic proof from finite curves.
