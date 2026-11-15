# Preliminary presentation: 4.5 minutes, then 30 seconds Q&A

Date: December 2, 2026. Fill in team names in the LaTeX source. The script contains 448 spoken words, leaving roughly one minute of a 4.5-minute slot for explaining plots and pauses at 130 words/minute. Timings include those pauses. Rehearse before presenting; Q&A is separate from the 270-second talk.

## Slide 1 - Title (0:00-0:20)

Our project studies the exploration-exploitation trade-off in multi-armed bandits. We use real click observations to calibrate a simple probability model, then investigate how exploration strategies and reward gaps affect learning and cumulative regret.

## Slide 2 - Introduction (0:20-1:05)

Imagine a recommendation system choosing which item to display. It observes a click or no click only for the selected item, and does not know each item's reward probability. Exploitation chooses what currently looks best. Exploration collects information about uncertain alternatives. A lucky early click can make a poor item look promising, especially when clicks are rare. We compare exploration strategies and vary their exploration intensity and reward gaps to understand how probability estimates influence decisions.

## Slide 3 - Methodology (1:05-2:10)

We use the Open Bandit Dataset under the random logging policy, campaign all, and recommendation position two. Eight items were already selected in our preprocessing notebook. Recomputing their statistics gives 45,505 historical impressions. The fitted click probabilities range from about 0.081 to 1.024 percent. We generate fresh independent Bernoulli rewards from these fitted probabilities, rather than replaying the historical log. We compare epsilon-greedy, UCB1, and Thompson Sampling against a random reference. UCB1 adds a confidence bonus motivated by Hoeffding's inequality. Thompson Sampling updates Beta distributions after successes and failures and samples plausible means. Pseudo-regret sums the probability loss from selecting inferior items. Each main algorithm receives the same fitted environment over 500 independent runs of 100,000 decisions.

## Slide 4 - Numerical results (2:10-3:20)

The curves show mean cumulative pseudo-regret, with pointwise Monte Carlo uncertainty. At 100,000 decisions, random selection has regret about 635. Fixed epsilon at 0.10 gives about 124, UCB1 about 593, and Thompson Sampling about 68. Why does canonical UCB1 explore so much? Its distribution-free confidence bonuses remain much larger than these small click-probability gaps, so it continues sampling inferior items. This does not contradict its logarithmic expected-regret upper bound. The theorem does not promise the best finite-horizon constant, and these sparse rewards delay discrimination. Thompson Sampling performs well here using the Bernoulli likelihood, but these results do not establish a universal policy ranking.

## Slide 5 - Results and conclusion (3:20-4:30)

The exploration study shows a trade-off within epsilon-greedy. With no continued exploration, a first lucky click can lock the algorithm onto an inferior item. Large epsilon keeps spending reward on exploration after learning. Among the fixed values tested at this budget, 0.10 has the lowest mean regret. That is an instance-specific sensitivity result, not a generally optimal parameter. We also ran actual two-item gap comparisons and a nested bootstrap sensitivity analysis. Smaller gaps make identification harder but reduce the cost of each error. Historical CTR estimates remain uncertain because observed clicks are sparse and the items were selected using the same data. Our remaining work is to synthesize the findings into the assessment reports and rehearse the final delivery.

## Q&A preparation (not part of the timed talk)

- **Are 100,000 decisions possible with 45,505 impressions?** Yes. We simulate from fitted Bernoulli probabilities, equivalent to independent historical resampling with replacement. We are not consuming the log.
- **Is the best real-world item known?** Item 60 is best in the fitted vector. Historical estimation, dependence, and selection uncertainty prevent treating that as population certainty.
- **Do plot intervals include CTR uncertainty?** E1 intervals quantify simulation variability conditional on one vector. E4 varies vectors separately using an explicit outer/inner design.
- **Did UCB1 fail its guarantee?** No. It uses the canonical coefficient and bounded-reward assumptions in simulation; its upper bound can be conservative at these small gaps and finite horizons.
- **Why no replay?** Restricting logs to eight items alone does not establish a valid uniform eight-arm replay policy, so we make a calibrated-simulation claim instead.

Sources: OBD documentation and dataset paper; Auer et al. (2002), Theorem 1; Russo et al. (2018). Full links are in `docs/sources.md`.
