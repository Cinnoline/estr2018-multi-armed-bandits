# Speaker notes — annotated 4:50 two-person delivery

Presentation date: December 2, 2026. This revision follows the finalized six pages of `main.pdf` and the displayed **500 independent runs of 100,000 rounds**. The slides, algorithms, data, configurations, and executed results are unchanged. No experiment was rerun for this revision.

**Oral target: 4:50 (290 seconds).** One partner speaks while the other writes; writing is **concurrent**, not an added silent block. The marked speech contains **547 words**. At 120 words/minute, the words alone take about 273.5 seconds, leaving about 16.5 seconds for pointing, slide changes, and the handover. Mathematical numbers need deliberate delivery, so these are planning estimates, not measured timings or a guarantee. Rehearse together with the actual slides.

**Roles:** A presents pages 1–4 (0:00–2:35); B presents pages 5–6 (2:35–4:50). The other presenter writes. Keep one person addressing the audience. If writing is delayed, omit an optional label rather than stop the speech.

| Page | Speaker | Oral slot | Cumulative end | Partner activity |
|---|---|---:|---:|---|
| 1 | A | 10s | 0:10 | B prepares equations |
| 2 | A | 35s | 0:45 | B prepares equations |
| 3 | A | 35s | 1:20 | B prepares equations |
| 4 | A | 75s | 2:35 | B prepares equations |
| 5 | B | 90s | 4:05 | A supports / annotates |
| 6 | B | 45s | 4:50 | A supports / annotates |

The marked passages exactly match [script.md](script.md). Additional notes are for preparation and questions; do not read them as extra timed speech.

## Slide 1 — Title

**Speaker A; oral time 0:00–0:10 (10 seconds).**
**Purpose:** Introduce the exploration–exploitation question.

<!-- spoken:start -->
Our project studies how exploration and exploitation affect learning and regret in stochastic multi-armed bandits.
<!-- spoken:end -->

### Pointing and transition

Face the audience. Do not read the institution or date. Move directly to the general bandit definition.

### Partner task

B stands ready; no title writing.

## Slide 2 — Introduction

**Speaker A; oral time 0:10–0:45 (35 seconds).**
**Purpose:** Define stochastic MAB and exploitation before introducing the application.

<!-- spoken:start -->
Each arm in a stochastic bandit has a fixed unknown reward distribution. We choose an arm and observe only its reward. Exploration gathers information; exploitation chooses the highest current expected-reward estimate. In our application, the learner is a recommendation platform and arms are products. A click gives reward one and no click zero. We investigate how exploration strategies affect cumulative regret.
<!-- spoken:end -->

### Pointing and transition

Point once at the partial-feedback definition. Exploitation uses the learner’s current estimate, not the true or fitted best arm. Keep the recommendation-platform example brief.

### Partner task

B leaves the board clear. Do not introduce equations before defining the problem.

## Slide 3 — Real-world-calibrated Bernoulli bandit

**Speaker A; oral time 0:45–1:20 (35 seconds).**
**Purpose:** Connect historical CTR estimates to the fixed, hidden simulator probabilities.

<!-- spoken:start -->
Our eight arms are calibrated from ZOZO's Open Bandit Dataset on Hugging Face, using campaign all, random logging, and position two. Historical clicks divided by impressions give each fitted CTR. Even the highest rate is only about one percent, so most rewards are zero. The Wilson intervals show historical estimation uncertainty. The fitted probabilities define the simulator but remain hidden from the policies.
<!-- spoken:end -->

### Pointing and transition

Point to the item IDs, the percent axis, and item 60. The fitted best rate is about 1%, not probability one. Point briefly at the Wilson intervals; they concern historical CTR estimates.

### Partner task

B writes W1, historical clicks/impressions, on the upper right while A introduces the dataset.

## Slide 4 — Methodology

**Speaker A; oral time 1:20–2:35 (75 seconds).**
**Purpose:** State the fresh reward model and the actual parameters of every compared policy.

<!-- spoken:start -->
Historical observations estimate probabilities; each interaction then generates a fresh Bernoulli reward. This supports one hundred thousand rounds in each of five hundred independent runs, with one initial pull per arm. Every policy receives zero or one, not a fractional CTR as its reward. Random ignores feedback. Fixed epsilon is point one: ten percent uniform exploration and ninety percent greedy selection. UCB1 uses this Hoeffding-based mean-plus-bonus rule, with coefficient two inside the square root and no tuned exploration parameter. Thompson starts with Beta one-one, a uniform prior. Each click increments its first parameter; each non-click increments its second. Its posterior is therefore Beta one plus successes, one plus failures. It samples a probability for every arm and chooses the largest; the observed reward is still Bernoulli. Pseudo-regret adds expected clicks sacrificed relative to the best fitted arm.
<!-- spoken:end -->

### Pointing and transition

Trace choose → fresh 0/1 reward → update. Point to the algorithm table, then W2 for the two Beta parameters and W3 for the fixed coefficient 2. Finish with the slide’s pseudo-regret equation. Hand over to B with “Now let’s look at the numerical results.” Allow for this in the transition budget.

### Partner task

B writes W2 (Beta prior and posterior) early and W3 (UCB1 mean plus bonus and reward support) next. Both must be ready before the algorithm explanation ends and before the handover at 2:35. Writing overlaps A’s speech.

### Actual settings to know

- Shared environment: eight independent stationary Bernoulli arms; reward is 0/1, support $[0,1]$; fixed historical CTRs are hidden from the learners. Each policy starts with one randomized-order pull per arm, included in the 100,000-round budget.
- Fixed epsilon: 0.10. Its random branch samples all eight arms, including the apparent best. Ties between empirical maximizers are randomized.
- UCB1: $b_i(t)=\sqrt{2\ln t/N_i(t-1)}$, natural log, coefficient 2 inside the root, no tuning, no epsilon and no Bayesian prior. The input mean is simulated successes divided by simulated pulls, not the historical CTR.
- Thompson: independent Beta(1,1) priors; after data, $\alpha_i=1+s_i$, $\beta_i=1+f_i$. Posterior mean is $(1+s_i)/(2+s_i+f_i)$, but the policy samples instead of simply choosing the highest posterior mean. Actual reward is still Bernoulli.
- Random: uniform among eight arms after the shared initialization; rewards do not alter its choices.

The reward range does **not** become $[0,0.01024]$ just because all fitted means are small: a click still pays one. The generic `PolicySpec` object carries default fields for multiple policy kinds; only the fields used by a policy’s branch are actual parameters of that algorithm.

## Slide 5 — Numerical results

**Speaker B; oral time 2:35–4:05 (90 seconds).**
**Purpose:** Explain the relative-bonus mechanism and why the other policies allocate pulls differently.

<!-- spoken:start -->
Mean final pseudo-regret is about six hundred thirty-five for Random, one hundred twenty-four for epsilon-greedy, five hundred ninety-three for UCB1, and sixty-eight for Thompson. Why the difference? UCB1's bonus depends on time and pull count, not the observed Bernoulli variance. At one hundred thousand rounds, bonuses are around point zero four, while the best-versus-second gap is about point zero zero four seven. But a large common bonus would not change the ranking. Less-sampled weaker arms get larger bonuses. In the saved data, the second-best arm's bonus advantage offsets the best arm's higher estimated mean, keeping their optimistic scores almost equal. UCB1 therefore continues sampling weaker arms extensively. Epsilon-greedy instead exploits the leading estimate ninety percent of the time, although early mistakes remain possible. Thompson uses both clicks and non-clicks to update its posterior. Repeated failures lower the posterior mean and reduce the chance of a high candidate draw, while promising arms increasingly win. The best arm receives about seventeen percent of UCB1's pulls, versus eighty percent for epsilon-greedy and ninety percent for Thompson. These finite-horizon findings do not contradict UCB1's theoretical guarantee.
<!-- spoken:end -->

### Pointing and transition

Point to the four displayed endpoints once. Explain the square-root term in W3, then the two rows in W4. Say why the weaker arm gets the larger bonus before comparing magnitudes. Return to epsilon-greedy and Thompson; use the allocation percentages as supporting evidence, not a universal theorem.

### Partner task

A writes W4, the two actual single-run index rows, while B gives the endpoint comparison and explains the bonus inputs. Finish before B says “In the saved data.” B points only when A has stepped aside. W4 is an unexecuted next-index diagnostic from a saved 100,000-round state, not an extra experimental round.

### Mechanism in detail — preparation, not extra speech

1. The empirical means are already informative at the endpoint; “UCB1 never observes clicks” is not the explanation.
2. Its confidence bonus uses bounded support and $t,N_i$, without an explicit Bernoulli variance term $p_i(1-p_i)$. Rare-click means have small variance relative to the generic bounded-reward setting, so the radius can be conservative. Low CTR does not directly appear in, or enlarge, the formula.
3. Selecting a promising arm increases its count and reduces its bonus. Less-sampled alternatives retain a larger bonus, offsetting their lower means. The *relative* bonuses keep them competitive.
4. In the saved first replication, $b_{47}-b_{60}=0.004242883$, while $\overline X_{60}-\overline X_{47}=0.004229752$. Thus $U_{47}-U_{60}=0.000013131>0$. A mean-only choice would select 60; the UCB ranking would select 47 in that endpoint diagnostic. It is not a record of an executed round 100,001.
5. Across all 500 runs, the best fitted arm receives about 16.94% of UCB1 pulls, 80.52% of fixed-epsilon pulls, and 89.76% of Thompson pulls. This supports the allocation explanation of the displayed regret, together with the gaps of the other arms. It is an across-run average, not every run’s trajectory.
6. Thompson’s Beta–Bernoulli model changes posterior tail probabilities using clicks and non-clicks. Epsilon-greedy has a fixed 10% uniform exploration branch and can exploit the leader without waiting for narrow upper bounds. Both can allocate more to a learned leader at this horizon; both can also make early mistakes. The theoretical UCB1 guarantee is neither invalidated nor a prediction that it must win at 100,000 decisions.

Use the new text illustration for the full eight-arm single-run table and exact arithmetic. The old across-run average bonuses are also valid diagnostics, but never combine an average bonus and one run’s empirical mean as if they were the same state.

## Slide 6 — Exploration sensitivity and conclusion

**Speaker B; oral time 4:05–4:50 (45 seconds).**
**Purpose:** Interpret fixed-epsilon sensitivity, uncertainty intervals, and the scope of the conclusion.

<!-- spoken:start -->
The final chart varies fixed epsilon. Zero means greedy, not Random: a lucky click can preserve a wrong ranking. Excessive exploration keeps sacrificing expected reward after learning. Point one is best among the tested values, not universally. Black error bars are ninety-five percent confidence intervals for mean regret across five hundred runs, conditional on fitted CTRs. The wider project also compares two-arm gaps and assesses CTR uncertainty by resampling clicks, refitting probabilities, and repeating simulations. Our conclusion concerns this fitted stationary model, not a universal ranking or live deployment.
<!-- spoken:end -->

### Pointing and transition

Point at epsilon 0, 0.10, and 0.20, then the capped error bars. Conclude facing the audience. Detailed gap and CTR-resampling procedures are Q&A material, rather than an extra closing paragraph.

### Partner task

A keeps W3/W4 visible and does not start another derivation. Save bootstrap equations and gap constructions for questions.

### Scope and uncertainty reminder

The last-page black intervals are approximate 95% Student t intervals for mean simulation regret across 500 independent runs, conditional on fixed CTRs. They are not a range covering 95% of runs, not UCB exploration bonuses, and not the Wilson intervals for historical CTRs on page 3. Epsilon 0 is greedy, not uniform Random.

For questions about the wider project: E3 uses the real fitted pairs (60,47), (60,37), (60,71); E4 resamples historical binary clicks within each selected arm, refits probabilities, and reruns policies under the refitted environments. These executed studies already exist; no new simulation was performed for this revision. Additional synthetic gap transformations and other eight-arm selections are alternatives, not completed new results.

## Parameter and mechanism answers — Q&A only

**What reward does UCB1 receive?** Exactly the same binary feedback as every policy: $X_t\mid A_t=i\sim\mathrm{Bernoulli}(\widehat p_i)$, click = 1 and non-click = 0. Its reward range is $[0,1]$. The small CTR is an expectation, not a fractional reward paid each round. Neither pseudo-regret nor the historical CTR vector is fed to UCB1 as a reward. The historical data calibrate the simulator; fresh draws create the 100,000 interactions.

**What are the UCB1 parameters?** The implemented index is $\overline X_i(t-1)+\sqrt{2\ln(t)/N_i(t-1)}$. The 2 inside the square root is fixed by this canonical UCB1 rule, not tuned. If written $\overline X_i+c\sqrt{\ln(t)/N_i}$, it means $c=\sqrt2$, not $c=2$. Natural logarithms and previous-pull counts are used. Every arm is pulled once first in randomized order. There is no UCB1 epsilon or Beta prior. A default field in a shared policy configuration does not mean that branch uses it.

**What are the Thompson parameters?** Each arm independently starts with $\alpha_0=\beta_0=1$, a uniform prior on its unknown Bernoulli probability. After the learner observes $s_i$ successes and $f_i$ failures, the posterior is $\mathrm{Beta}(1+s_i,1+f_i)$. A click increments the first shape and a non-click the second. The common initial pulls already count as observations. Each decision independently draws one candidate probability per arm and selects the largest. The Beta law models uncertainty about a probability; rewards remain Bernoulli. No historical click counts are added as prior evidence, and no low-CTR prior such as Beta(1,100) is used.

**Why does UCB1 keep exploring when it has already estimated the means?** It maximizes a conservative upper score, not the mean. Less-sampled arms have larger bonuses. In the first saved UCB1 replication, the best fitted arm 60 has empirical mean 0.010199 and bonus 0.036951; arm 47 has mean 0.005969 and bonus 0.041194. The second arm’s bonus advantage, 0.004243, slightly exceeds its mean disadvantage, 0.004230. Its full index is therefore slightly higher. All eight indices were checked; 47 is highest in this diagnostic. These are hypothetical next-decision scores computed from the saved 100,000-round endpoint, not an extra action or reward. See [the worked text illustration](ucb1_exploration_bonus_illustration.txt).

**Why can Thompson and epsilon-greedy behave differently?** UCB1’s radius depends on time, counts, and the known reward range; it contains no observed-variance term. This is conservative for these rare-click Bernoulli arms. Thompson instead changes the entire posterior using the Bernoulli likelihood. A failure lowers the posterior mean; accumulated evidence changes the chance that an arm wins a candidate draw. It still explores and can make mistakes. Fixed epsilon 0.10 uses an externally fixed exploration budget, with no requirement to shrink confidence bounds before exploiting. After initialization it explores uniformly among all eight arms 10% of the time and takes a sample-mean maximizer 90% of the time. Ties are randomized. It can lock onto an early mistaken leader, and its fixed exploration has a continuing cost. None of these observations establishes a universal ordering.

**Is a large bonus by itself enough to explain the result?** No. An identical bonus added to every arm cancels from the comparison. The decisive identity is $U_{47}-U_{60}=(\overline X_{47}-\overline X_{60})+(b_{47}-b_{60})$. The actual *difference* in bonuses offsets the estimated-reward difference. Also, zeros update UCB1’s count and empirical mean; it does not ignore failures. A low Bernoulli mean does not reduce the possible reward range below one.

## Mathematical guardrails and rehearsal

- The historical calibration $\widehat p_i$, the learner’s empirical mean $\overline X_i$, and a Thompson posterior draw $\widetilde p_i$ are different quantities. None is the observed 0/1 reward itself.
- The selected arms have 45,505 historical impressions. Fresh independent Bernoulli draws permit 100,000 simulated choices, but add no historical evidence. This is calibrated simulation, not replay evaluation.
- Pseudo-regret is a sum of expected-reward gaps, not an observed click deficit. The word “pseudo” does not follow from the number of historical observations being smaller than the simulated horizon.
- The E1 endpoints are Random 634.9787, fixed epsilon 0.10 123.6491, UCB1 593.1152, Thompson 67.6234. The independently seeded E2 epsilon 0.10 mean is 123.2788; do not replace one with the other.
- The bonus illustration uses final stored counts with $\ln(100001)$, exactly as the existing endpoint diagnostic does. It evaluates a formula on a saved state, not a new experimental horizon or an executed extra decision.
- The talk remains on the 100,000-round comparison. Full Hoeffding proofs, detailed gap constructions, bootstrap numerical tables, and longer-horizon records stay outside the timed speech.

Rehearse at the six time targets above. W3 and W4 have priority; W1 and optional labels may be skipped if writing falls behind. Speak the Beta parameters and the 0/1 reward definition explicitly. On page 5 explain why *different* bonuses change the ranking, rather than only reading “0.04 is bigger than 0.0047.” Do not add a second summary after the final spoken sentence. The 4:50 duration remains an estimate until rehearsed.

## Study documents

- [Slide-by-slide instructions](presentation_instructions.md)
- [Concurrent blackboard plan](blackboard_plan.md)
- [Worked UCB1 text illustration](ucb1_exploration_bonus_illustration.txt)
- [Existing mathematical Q&A](mathematical_qa.md)

Q&A is separate from the oral target. Give the short answer first, then expand only when asked.
