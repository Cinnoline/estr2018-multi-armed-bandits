# Complete oral script — 4:50, two presenters, 100,000-round slides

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

Only passages between the spoken markers belong to the timed speech. Delivery cues and the Q&A below are preparation material. Detailed calculations are in [the UCB1 illustration](ucb1_exploration_bonus_illustration.txt).

## Slide 1 — Title

**Speaker A; oral time 0:00–0:10 (10 seconds).**
**Purpose:** Introduce the exploration–exploitation question.

<!-- spoken:start -->
Our project studies how exploration and exploitation affect learning and regret in stochastic multi-armed bandits.
<!-- spoken:end -->

**Point / transition:** Face the audience. Do not read the institution or date. Move directly to the general bandit definition.

**Partner writing, concurrent:** B stands ready; no title writing.

## Slide 2 — Introduction

**Speaker A; oral time 0:10–0:45 (35 seconds).**
**Purpose:** Define stochastic MAB and exploitation before introducing the application.

<!-- spoken:start -->
Each arm in a stochastic bandit has a fixed unknown reward distribution. We choose an arm and observe only its reward. Exploration gathers information; exploitation chooses the highest current expected-reward estimate. In our application, the learner is a recommendation platform and arms are products. A click gives reward one and no click zero. We investigate how exploration strategies affect cumulative regret.
<!-- spoken:end -->

**Point / transition:** Point once at the partial-feedback definition. Exploitation uses the learner’s current estimate, not the true or fitted best arm. Keep the recommendation-platform example brief.

**Partner writing, concurrent:** B leaves the board clear. Do not introduce equations before defining the problem.

## Slide 3 — Real-world-calibrated Bernoulli bandit

**Speaker A; oral time 0:45–1:20 (35 seconds).**
**Purpose:** Connect historical CTR estimates to the fixed, hidden simulator probabilities.

<!-- spoken:start -->
Our eight arms are calibrated from ZOZO's Open Bandit Dataset on Hugging Face, using campaign all, random logging, and position two. Historical clicks divided by impressions give each fitted CTR. Even the highest rate is only about one percent, so most rewards are zero. The Wilson intervals show historical estimation uncertainty. The fitted probabilities define the simulator but remain hidden from the policies.
<!-- spoken:end -->

**Point / transition:** Point to the item IDs, the percent axis, and item 60. The fitted best rate is about 1%, not probability one. Point briefly at the Wilson intervals; they concern historical CTR estimates.

**Partner writing, concurrent:** B writes W1, historical clicks/impressions, on the upper right while A introduces the dataset.

## Slide 4 — Methodology

**Speaker A; oral time 1:20–2:35 (75 seconds).**
**Purpose:** State the fresh reward model and the actual parameters of every compared policy.

<!-- spoken:start -->
Historical observations estimate probabilities; each interaction then generates a fresh Bernoulli reward. This supports one hundred thousand rounds in each of five hundred independent runs, with one initial pull per arm. Every policy receives zero or one, not a fractional CTR as its reward. Random ignores feedback. Fixed epsilon is point one: ten percent uniform exploration and ninety percent greedy selection. UCB1 uses this Hoeffding-based mean-plus-bonus rule, with coefficient two inside the square root and no tuned exploration parameter. Thompson starts with Beta one-one, a uniform prior. Each click increments its first parameter; each non-click increments its second. Its posterior is therefore Beta one plus successes, one plus failures. It samples a probability for every arm and chooses the largest; the observed reward is still Bernoulli. Pseudo-regret adds expected clicks sacrificed relative to the best fitted arm.
<!-- spoken:end -->

**Point / transition:** Trace choose → fresh 0/1 reward → update. Point to the algorithm table, then W2 for the two Beta parameters and W3 for the fixed coefficient 2. Finish with the slide’s pseudo-regret equation. Hand over to B with “Now let’s look at the numerical results.” Allow for this in the transition budget.

**Partner writing, concurrent:** B writes W2 (Beta prior and posterior) early and W3 (UCB1 mean plus bonus and reward support) next. Both must be ready before the algorithm explanation ends and before the handover at 2:35. Writing overlaps A’s speech.

## Slide 5 — Numerical results

**Speaker B; oral time 2:35–4:05 (90 seconds).**
**Purpose:** Explain the relative-bonus mechanism and why the other policies allocate pulls differently.

<!-- spoken:start -->
Mean final pseudo-regret is about six hundred thirty-five for Random, one hundred twenty-four for epsilon-greedy, five hundred ninety-three for UCB1, and sixty-eight for Thompson. Why the difference? UCB1's bonus depends on time and pull count, not the observed Bernoulli variance. At one hundred thousand rounds, bonuses are around point zero four, while the best-versus-second gap is about point zero zero four seven. But a large common bonus would not change the ranking. Less-sampled weaker arms get larger bonuses. In the saved data, the second-best arm's bonus advantage offsets the best arm's higher estimated mean, keeping their optimistic scores almost equal. UCB1 therefore continues sampling weaker arms extensively. Epsilon-greedy instead exploits the leading estimate ninety percent of the time, although early mistakes remain possible. Thompson uses both clicks and non-clicks to update its posterior. Repeated failures lower the posterior mean and reduce the chance of a high candidate draw, while promising arms increasingly win. The best arm receives about seventeen percent of UCB1's pulls, versus eighty percent for epsilon-greedy and ninety percent for Thompson. These finite-horizon findings do not contradict UCB1's theoretical guarantee.
<!-- spoken:end -->

**Point / transition:** Point to the four displayed endpoints once. Explain the square-root term in W3, then the two rows in W4. Say why the weaker arm gets the larger bonus before comparing magnitudes. Return to epsilon-greedy and Thompson; use the allocation percentages as supporting evidence, not a universal theorem.

**Partner writing, concurrent:** A writes W4, the two actual single-run index rows, while B gives the endpoint comparison and explains the bonus inputs. Finish before B says “In the saved data.” B points only when A has stepped aside. W4 is an unexecuted next-index diagnostic from a saved 100,000-round state, not an extra experimental round.

## Slide 6 — Exploration sensitivity and conclusion

**Speaker B; oral time 4:05–4:50 (45 seconds).**
**Purpose:** Interpret fixed-epsilon sensitivity, uncertainty intervals, and the scope of the conclusion.

<!-- spoken:start -->
The final chart varies fixed epsilon. Zero means greedy, not Random: a lucky click can preserve a wrong ranking. Excessive exploration keeps sacrificing expected reward after learning. Point one is best among the tested values, not universally. Black error bars are ninety-five percent confidence intervals for mean regret across five hundred runs, conditional on fitted CTRs. The wider project also compares two-arm gaps and assesses CTR uncertainty by resampling clicks, refitting probabilities, and repeating simulations. Our conclusion concerns this fitted stationary model, not a universal ranking or live deployment.
<!-- spoken:end -->

**Point / transition:** Point at epsilon 0, 0.10, and 0.20, then the capped error bars. Conclude facing the audience. Detailed gap and CTR-resampling procedures are Q&A material, rather than an extra closing paragraph.

**Partner writing, concurrent:** A keeps W3/W4 visible and does not start another derivation. Save bootstrap equations and gap constructions for questions.

## Parameter and mechanism answers — Q&A only

**What reward does UCB1 receive?** Exactly the same binary feedback as every policy: $X_t\mid A_t=i\sim\mathrm{Bernoulli}(\widehat p_i)$, click = 1 and non-click = 0. Its reward range is $[0,1]$. The small CTR is an expectation, not a fractional reward paid each round. Neither pseudo-regret nor the historical CTR vector is fed to UCB1 as a reward. The historical data calibrate the simulator; fresh draws create the 100,000 interactions.

**What are the UCB1 parameters?** The implemented index is $\overline X_i(t-1)+\sqrt{2\ln(t)/N_i(t-1)}$. The 2 inside the square root is fixed by this canonical UCB1 rule, not tuned. If written $\overline X_i+c\sqrt{\ln(t)/N_i}$, it means $c=\sqrt2$, not $c=2$. Natural logarithms and previous-pull counts are used. Every arm is pulled once first in randomized order. There is no UCB1 epsilon or Beta prior. A default field in a shared policy configuration does not mean that branch uses it.

**What are the Thompson parameters?** Each arm independently starts with $\alpha_0=\beta_0=1$, a uniform prior on its unknown Bernoulli probability. After the learner observes $s_i$ successes and $f_i$ failures, the posterior is $\mathrm{Beta}(1+s_i,1+f_i)$. A click increments the first shape and a non-click the second. The common initial pulls already count as observations. Each decision independently draws one candidate probability per arm and selects the largest. The Beta law models uncertainty about a probability; rewards remain Bernoulli. No historical click counts are added as prior evidence, and no low-CTR prior such as Beta(1,100) is used.

**Why does UCB1 keep exploring when it has already estimated the means?** It maximizes a conservative upper score, not the mean. Less-sampled arms have larger bonuses. In the first saved UCB1 replication, the best fitted arm 60 has empirical mean 0.010199 and bonus 0.036951; arm 47 has mean 0.005969 and bonus 0.041194. The second arm’s bonus advantage, 0.004243, slightly exceeds its mean disadvantage, 0.004230. Its full index is therefore slightly higher. All eight indices were checked; 47 is highest in this diagnostic. These are hypothetical next-decision scores computed from the saved 100,000-round endpoint, not an extra action or reward. See [the worked text illustration](ucb1_exploration_bonus_illustration.txt).

**Why can Thompson and epsilon-greedy behave differently?** UCB1’s radius depends on time, counts, and the known reward range; it contains no observed-variance term. This is conservative for these rare-click Bernoulli arms. Thompson instead changes the entire posterior using the Bernoulli likelihood. A failure lowers the posterior mean; accumulated evidence changes the chance that an arm wins a candidate draw. It still explores and can make mistakes. Fixed epsilon 0.10 uses an externally fixed exploration budget, with no requirement to shrink confidence bounds before exploiting. After initialization it explores uniformly among all eight arms 10% of the time and takes a sample-mean maximizer 90% of the time. Ties are randomized. It can lock onto an early mistaken leader, and its fixed exploration has a continuing cost. None of these observations establishes a universal ordering.

**Is a large bonus by itself enough to explain the result?** No. An identical bonus added to every arm cancels from the comparison. The decisive identity is $U_{47}-U_{60}=(\overline X_{47}-\overline X_{60})+(b_{47}-b_{60})$. The actual *difference* in bonuses offsets the estimated-reward difference. Also, zeros update UCB1’s count and empirical mean; it does not ignore failures. A low Bernoulli mean does not reduce the possible reward range below one.

For other questions use [mathematical_qa.md](mathematical_qa.md), which is unchanged. Use [speaker_notes.md](speaker_notes.md) for rehearsal annotations and [blackboard_plan.md](blackboard_plan.md) for concurrent writing. Q&A is outside the 4:50 speech.
