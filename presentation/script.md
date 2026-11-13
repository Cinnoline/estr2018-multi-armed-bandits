# Five-minute presentation script

Six slides, target 5:00 including short pauses. There are 540 spoken words: about 4:10 at 130 words/minute, leaving about 50 seconds for pauses and explaining the plots. The actual delivery should be rehearsed. Sources and replication details appear in slide notes. Team members can split after slide 3.

## Slide 1 - Multi-Armed Bandits (0:00-0:35)

Imagine choosing which advertisement to show. Each display gives a click or no click, but the click probabilities are unknown. We want to earn clicks while learning which advertisement is best. This is the exploration-exploitation problem. Our project asks how different ways of representing uncertainty change learning efficiency, and why a harder identification problem does not always mean greater regret.

## Slide 2 - Five exploration strategies (0:35-1:35)

We compare five strategies. Random selection is our reference. Fixed epsilon-greedy explores randomly a fixed fraction of the time, while a decreasing version reduces that fraction over time. UCB1 adds an uncertainty bonus to each empirical reward average. Hoeffding's inequality bounds a fixed-sample estimation error exponentially in the sample size. Choosing a failure level proportional to t to the minus four gives the square-root bonus shown here. Adaptive sample sizes require union bounds over possible counts, so this is more subtle than a fixed confidence interval. Thompson Sampling uses Bayesian inference instead. A success or failure updates a Beta posterior, and the algorithm samples one plausible probability for each arm before choosing the largest.

## Slide 3 - Regret changes with the horizon (1:35-2:35)

We ran 512 independent replications per configuration. Here the arm probabilities are 0.6, 0.5, 0.4, and 0.3. Pseudo-regret adds the difference between the best probability and the probability of the chosen arm. At 30,000 decisions, Thompson Sampling has mean regret about 49, compared with 263 for UCB1 and 480 for fixed epsilon 0.10. This does not contradict UCB1's logarithmic guarantee: a valid upper bound need not have the best finite-horizon constant. The ranking also depends on time. Fixed epsilon beats UCB1 at 500 decisions, but UCB1 performs better by 30,000. Decreasing exploration performs well on average, although occasional poor learning runs make it much more variable.

## Slide 4 - Smaller gaps make identification harder (2:35-3:25)

Next we use two arms and vary their probability gap while keeping their center at one half. The left plot shows that smaller gaps make the optimal arm harder to identify. However, look at the regret plot: the values need not increase as the gap shrinks. Each wrong choice costs exactly the gap, so a small gap means both more mistakes and cheaper mistakes. For UCB1, mean regret peaks at an intermediate tested gap. This is why we need both optimal-action selection and regret to understand learning difficulty.

## Slide 5 - Hoeffding concentration in direct samples (3:25-4:20)

To connect the bandit results directly to probability, we independently generate fixed-size Bernoulli samples. We count how often the empirical probability differs from one half by at least 0.1. The empirical probabilities track exact binomial calculations, while Hoeffding remains above them. With 100 observations, the empirical deviation probability is about 0.056, compared with a bound of 0.271. The bound is useful but conservative, helping explain UCB1's exploration cost. At 500 observations, our experiment sees no deviations, but the exact event probability is still positive. Zero observed events do not establish impossibility.

## Slide 6 - Conclusions and scope (4:20-5:00)

Our investigation shows that uncertainty representation matters: confidence optimism and posterior sampling explore differently. We also find that identifying the best option and minimizing opportunity cost are different objectives. The notebook includes further studies of exploration parameters and the number of arms. All figures come from executed, seeded simulations with tests and saved results. Our conclusions apply to the stationary Bernoulli instances we studied. Finite simulations do not prove asymptotic regret rates, and the observed ranking changes across horizons and environments.
