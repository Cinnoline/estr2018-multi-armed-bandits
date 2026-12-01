# Presentation instructions for the finalized six-page deck

Prepared December 1, 2026. Read this alongside [the exact speech](script.md), [board plan](blackboard_plan.md), [Q&A](mathematical_qa.md), and [the worked UCB1 illustration](ucb1_exploration_bonus_illustration.txt). These are study notes, not additional timed speech. The slides are unchanged.

Use a **4:50 oral target**, as requested. A presents pages 1–4; B presents pages 5–6. The other partner writes concurrently. Writing duration is a readiness deadline, not extra silent presentation time. All main result explanations refer to the **500-run, 100,000-round** figures in the finalized PDF. No experiment is rerun and no longer-horizon result is inserted into the talk. Acknowledge that the slide's “Follow-up” studies already exist in the wider project.

## Slide 1 - Title

### 1. Purpose of this page

Introduce the question of learning while earning rewards. Present the work as a probability investigation, not a new recommendation product or a proof of a new theorem.

### 2. What to present verbally

Use the opening sentence in the speech. It establishes the subject without using the time to read the title, institution, or date. The practical example follows the general mathematical problem on slide 2.

### 3. What to point at on the slide

A brief gesture toward the title is enough. The PDF still contains student-name placeholders. Since the slides are frozen for this task, this is an unresolved submission detail to check with the team, not a reason to edit or recompile the deck here.

### 4. What to write on the blackboard

Nothing. A speaks while B stands ready. Leave the left half for UCB1 and the upper right for W1 (historical estimation) and W2 (Beta updating). Do not spend the opening time writing the title.

### 5. Explanation of notation

“MAB” abbreviates multi-armed bandit. An arm is an available action. There is no state-transition model in this project.

### 6. Mathematical intuition

A decision changes both reward earned and information available for later decisions. This dependence is what distinguishes the problem from estimating eight unrelated proportions with a predetermined sample allocation.

### 7. Why this explanation is necessary

The audience needs the sequential-decision question before seeing a dataset or a policy ranking.

### 8. Timing and priority

Allocate 10 seconds of oral time to A. Extra background and title writing: omit.

## Slide 2 - Introduction

### 1. Purpose of this page

Define a standard stochastic bandit, then explain whose decisions the model represents.

### 2. What to present verbally

Say that each arm has a fixed unknown reward law and only the selected reward is observed. “Fixed” is stationarity; “unknown” refers to the learner. In the application, the platform chooses which product to display, a click is one, and no click is zero. Exploitation chooses the highest current expected-reward estimate. Exploration gathers information that might change that choice.

The scientific aim is to understand learning strategies. The practical motivation is to make better recommendations under uncertainty. We are neither modeling a consumer choosing a purchase nor determining a universally best product.

### 3. What to point at on the slide

Point once at the partial-feedback phrase. Explain the platform/product/click mapping facing the audience. Do not read all three bullets aloud. The third bullet mentions reward gaps, but avoid opening a second research story yet.

### 4. What to write on the blackboard

No mandatory writing. If asked in Q&A, write this short mapping:

`platform = learner; product = arm; click/no click = 1/0`.

Do not add it during the timed talk; it repeats the oral example.

### 5. Explanation of notation

For preparation, $K$ is the number of arms, $A_t$ is the arm selected at decision $t$, and $X_t$ is its observed reward. The unknown population CTR is conceptually different from both the frozen historical calibration and the learner's current estimate.

### 6. Mathematical intuition

A greedy estimate may be wrong after a lucky early click. Uniform random exploration can discover alternatives, but it also selects inferior arms even when the ranking is already clear. The relevant loss is expected clicks sacrificed over many decisions.

### 7. Why this explanation is necessary

It prevents the dataset application from replacing the general bandit definition and avoids confusing exploitation with “pick any arm that seems reasonably good.”

### 8. Timing and priority

Allocate 35 seconds of oral time to A. General definition, partial feedback, platform perspective, and exploration/exploitation are essential. B does not add a new formula here. Formal filtrations and regret theorems are preparation only.

## Slide 3 - Real-world-calibrated Bernoulli bandit

### 1. Purpose of this page

Explain how historical observations determine the eight reward laws and why the low click scale matters.

### 2. What to present verbally

The provider is ZOZO and the matching Hugging Face repository is `zozonext/open-bandit`, file `random/all/all.csv`. Its published SHA-256 matches the local CSV exactly. Use a short spoken source description; the full URL and fingerprint belong in Q&A.

At position 2, use 79 eligible items out of 80 observed item IDs, with at least 1,000 impressions and five clicks per eligible item. The preprocessing chooses distinct items nearest eight evenly spaced eligible-CTR quantiles and orders them by CTR. Eight is a manageable, deliberately varied experimental action set, not an optimal number justified by a theorem. Position 1 had the highest aggregate CTR, but the user's original selection notebook explicitly fixes position 2. Do not claim position 2 was chosen for having the highest CTR.

Historical CTRs become fixed Bernoulli parameters. Each policy must estimate these parameters from newly generated feedback. The historical observations are not provided to the policy as an initial training dataset.

### 3. What to point at on the slide

Point to the eight item IDs and the percent axis. The largest bar is about 1%, not probability 1. Item 60 has the highest fitted CTR. Emphasize the word “fitted.” Most simulated observations will consequently be zeros. Skip reading each historical count or the logging-policy settings.

The black intervals are historical Wilson intervals. Their meaning differs from the simulation-regret error bars on slide 6. State this in response to a question; it need not interrupt the main narrative.

### 4. What to write on the blackboard

B can prepare W1 while A explains the source and bars. Write the ratio, but leave the item-60 arithmetic for Q&A:

$$\widehat p_i=\frac{c_i}{n_i},\qquad \widehat p_{60}=\frac{58}{5666}\approx0.01024.$$

Here $c_i$ counts historical clicks and $n_i$ historical impressions. Do not confuse these historical counts with simulated $N_i(t)$.

### 5. Explanation of notation

- $p_i^{\mathrm{real}}$: unknown population click probability, if a stationary population model is appropriate.
- $\widehat p_i$: historical clicks/impressions; frozen environment parameter during main simulations.
- $\overline X_i(t)$: learner's running empirical mean from its own simulated pulls.
- $\widetilde p_i(t)$: a candidate probability drawn from a Thompson posterior.

Only the simulator and evaluator use the historical vector directly. The policy receives rewards and counts, not that vector.

### 6. Mathematical intuition

For Bernoulli observations, the empirical distribution places mass $\widehat p_i$ on one and $1-\widehat p_i$ on zero. Drawing directly from that Bernoulli law is equivalent in distribution to independent within-arm resampling with replacement. It is not chronological consumption or replay. The 45,505 selected impressions estimate the model; 100,000 simulated decisions sample it. More simulation does not increase the original historical evidence.

### 7. Why this explanation is necessary

It establishes the link to real observations while keeping model-based findings distinct from deployment performance, and it prepares the small-gap explanation of UCB1.

### 8. Timing and priority

Allocate 35 seconds of oral time to A. B writes W1 concurrently, taking about 8 seconds. Source, calibration, rare-click scale, hidden parameters, and the distinction between historical intervals and simulator parameters are essential. Exact selection quantiles, source checksum, and selection effects are Q&A material. Daily aggregates exist, but no formal stationarity test was executed.

## Slide 4 - Methodology

### 1. Purpose of this page

State what is simulated, exactly which parameters are used, and what regret measures. The current slide stays unchanged; the board and speech supply the parameter details.

### 2. What to present verbally

The historical CTRs calibrate a probability model. At every decision the policy selects one arm, receives a new 0/1 draw, and updates its own observations. The historical log is not consumed or extended. The main experiment has eight arms, 500 independent replications, and 100,000 decisions per replication. One initial pull per arm in randomized order is included in that budget for every policy.

**Parameter checklist — know all of this, but speak only the concise script:**

| Component | Actual setting / rule | What it means |
|---|---|---|
| Common reward | $X_t\mid A_t=i\sim\mathrm{Bernoulli}(\widehat p_i)$; click 1, non-click 0 | Reward support $[0,1]$; all policies receive the same type of feedback. |
| Fixed epsilon | $\epsilon=0.10$ | 10% uniform exploration over all eight arms, 90% empirical-mean maximization. |
| UCB1 | $\overline X_i+\sqrt{2\ln t/N_i}$ | Fixed canonical 2 inside root, natural log, pre-decision counts; no tuned coefficient. |
| Thompson | Independent $\alpha_0=1,\beta_0=1$ for every arm | Uniform prior on the unknown Bernoulli probability; no historical counts in the prior. |
| Thompson update | $\alpha_i=1+s_i,\beta_i=1+f_i$ | Click increments first shape; non-click increments second. Draw one candidate per arm and select the largest. |
| Random | Uniform over all eight arms after initialization | Does not adapt to rewards. |
| Ties | Random tie-breaking | Avoids a fixed-index preference among equal empirical means / indices. |

The learner's mean is $\overline X_i=s_i/N_i$, based on its own simulated history. It is not the historical fitted CTR known to the evaluator. UCB1 observes the reward, not regret. The actual reward range is $[0,1]$, even though the means are below about 0.011. A possible click still has value one. Thus one cannot silently substitute the largest CTR for the reward-range width in Hoeffding's formula.

If asked about coefficient conventions, $\sqrt{2\ln t/N_i}$ equals $c\sqrt{\ln t/N_i}$ with $c=\sqrt2$. Saying “coefficient 2” is correct only when locating it **inside** the square root. The shared policy dataclass has default epsilon/alpha/beta fields, but UCB1's branch uses none of them. Do not mistake unused configuration fields for UCB hyperparameters.

For Thompson, the two ones are prior shape parameters. The common initial pull immediately updates them to Beta(2,1) after a click or Beta(1,2) after a non-click. The posterior mean is $(1+s_i)/(2+N_i)$; the algorithm draws from the posterior, rather than just choosing the largest posterior mean. Rewards remain Bernoulli, not Beta. No special low-CTR Beta(1,100) prior was used.

Pseudo-regret sums expected reward gaps relative to the best arm of the fitted environment. Its name is independent of historical sample size and independent of whether rewards are simulated.

### 3. What to point at on the slide

Trace the choose/draw/update loop once. Point to the algorithm table for the three mechanisms, then the prepared W2 and W3 when naming their parameters. Finish at the already displayed pseudo-regret formula. Do not copy that formula onto the board.

### 4. What to write on the blackboard

B writes W2 early on the upper right:

$$\alpha_0=\beta_0=1,\qquad p_i\mid D_i\sim\mathrm{Beta}(1+s_i,1+f_i).$$

Then B writes W3 on the left:

$$U_i(t)=\overline X_i(t-1)+\underbrace{\sqrt{2\ln t/N_i(t-1)}}_{\text{bonus}},\qquad X\in\{0,1\}.$$

Circle the 2 and label it “fixed.” Allow about 15 seconds for W2 and 25 seconds for W3, both during A's 75-second methodology explanation. Finish before the handover at 2:35. Optional labels can be omitted without interrupting the speaker.

### 5. Explanation of notation

$t$ is the next decision number, $N_i(t-1)$ the previous pulls, $s_i$ the successes, $f_i=N_i-s_i$ the failures, and $\overline X_i$ their mean. $\widehat p_i$ is frozen historical calibration, not a policy input. $\widehat p^*$ is the largest fitted mean. $\alpha_i,\beta_i$ describe posterior uncertainty about the mean, not the reward realization.

### 6. Mathematical intuition

UCB1 chooses the largest optimistic upper score. Its bonus uses counts/time and the bounded reward range. Thompson uses the Bernoulli likelihood and a prior to sample plausible probabilities. Epsilon-greedy uses a fixed random exploration probability. These are three different ways to turn uncertainty into decisions. They use feedback differently; none knows the fitted answer in advance.

### 7. Why this explanation is necessary

It answers the expected parameter questions and prevents three common errors: treating CTRs as per-round rewards, treating Beta as a reward law, and calling an unused epsilon field a UCB1 parameter.

### 8. Timing and priority

Allocate 75 seconds of oral time to A, with B writing concurrently. Essential spoken settings: fresh 0/1 draws, 500 by 100,000, epsilon 0.10, fixed 2 inside the UCB root, and Beta(1,1) updated with successes/failures. The parameter table and full algebra are study/Q&A material. Hand over at 2:35.

## Slide 5 - Numerical results

### 1. Purpose of this page

Explain the causal mechanism behind the large observed regret differences at this horizon. Do not merely call UCB1 “too exploratory,” or claim a universal performance ranking.

### 2. What to present verbally

Use the four displayed means: Random 635.0, fixed epsilon 0.10 123.6, UCB1 593.1, Thompson 67.6. Then explain the following chain in accessible language; the exact table below is preparation, not an extra paragraph to read aloud.

1. **Rare clicks, small gaps, ordinary reward range.** Fitted CTRs are approximately 0.00081–0.01024, with the top-two gap 0.004743. The means and Bernoulli variances are small, but a click still gives one. Canonical UCB1 uses a general bounded-reward Hoeffding radius, without an explicit empirical variance term. It is conservative for these instances; low CTR does not appear directly in the bonus.
2. **The bonus stays wide at this horizon.** Saved average endpoint bonuses span 0.03688–0.04631, while the fitted top-two gap is 0.004743. These are probability units. The scale motivates examining the indices, but is not by itself proof of a wrong ranking.
3. **Unequal counts produce the decisive bonus difference.** More pulls lower an arm's bonus. A promising arm therefore loses some optimism as it is sampled, while less-sampled inferior arms keep larger bonuses. Their bonus advantage offsets their mean disadvantage. A common large bonus added to every arm would cancel and change no ranking.
4. **The saved state demonstrates this mechanism.** In the first stored UCB1 replication, after exactly 100,000 rounds:

   | Item | Pulls | Successes | Empirical mean | Next-index bonus | Total index |
   |---|---:|---:|---:|---:|---:|
   | 47 | 13,569 | 81 | 0.005969489 | 0.041194014 | 0.047163503 |
   | 60 | 16,864 | 172 | 0.010199241 | 0.036951131 | 0.047150372 |

   The bonus advantage of 47 is 0.004242883; the empirical-mean advantage of 60 is 0.004229752. Thus $U_{47}-U_{60}=0.000013131>0$. Checking all eight indices confirms 47 is highest. A mean-only choice would choose 60. These are **hypothetical next-decision scores**, computed read-only from the saved endpoint with $\ln(100001)$, matching the existing diagnostic definition. No extra action/reward was generated, and the experiment remains 100,000 rounds.
5. **Repeated allocation has a cost.** Across 500 runs, the best fitted arm receives 16.94% of UCB1 pulls, 80.52% of fixed-epsilon pulls, and 89.76% of Thompson pulls. UCB1's empirical means are already close to the fitted CTRs on average; continued optimism, rather than an absence of observed clicks, sustains exploration. Regret depends on the entire allocation and every arm's gap, not only best-arm frequency.
6. **Why the other mechanisms differ.** Fixed epsilon uses a fixed 10% uniform exploration branch and otherwise exploits the empirical leader. It does not wait for conservative bounds to separate. This can concentrate quickly on the best arm, but can also exploit an early mistaken leader. Thompson uses successes and failures in the Beta–Bernoulli likelihood: each failure lowers the posterior mean, and growing evidence changes the probability of winning a posterior draw. Promising arms increasingly dominate the sampling comparison on these runs. Thompson still explores, has a non-oracle uniform prior, and has no universal finite-horizon superiority claim.

The full eight-arm example and across-run diagnostics are in [ucb1_exploration_bonus_illustration.txt](ucb1_exploration_bonus_illustration.txt). UCB1 does not ignore failures: zeros alter its count and empirical mean. Its bonus simply lacks an observed-variance term. Nor should one claim that large bonus magnitude alone forces bad decisions. The correct explanation is **bonus differences counteracting estimated-mean differences**.

### 3. What to point at on the slide

Read the endpoints once. Point at UCB1 and Random, then use W3/W4 to explain the mechanism. Return to epsilon-greedy and Thompson when contrasting their decision rules. Do not attempt to locate a precise curve-crossing threshold or treat overlap of shaded pointwise intervals as a formal pairwise test.

### 4. What to write on the blackboard

B already wrote W3 while A presented page 4. A now writes W4 underneath, while B speaks:

```text
Saved run, 100k endpoint (next-index diagnostic)
47: 0.005969 + 0.041194 = 0.047164
60: 0.010199 + 0.036951 = 0.047150
      mean       bonus        UCB
```

Allow about 25–30 seconds of concurrent writing. B points after the rows are ready, around the words “In the saved data.” Rounding to six decimals preserves the displayed ordering. Do not add the fitted gap into this one-run subtraction: the relevant comparison here is between that run's empirical means. The fitted top-two gap mentioned orally is a separate, fixed environment quantity.

For a question, write the identity $U_{47}-U_{60}=(\overline X_{47}-\overline X_{60})+(b_{47}-b_{60})$. This makes the cancellation argument explicit. It is optional Q&A writing, not a third timed equation.

### 5. Explanation of notation

$U_i$ is an optimistic decision index, not an estimated click probability by itself and not an observed reward. $b_i$ is the square-root bonus. $\overline X_i$ is the empirical mean in that saved run; $\widehat p_i$ is the fixed fitted simulator mean. The diagnostic uses $N_i(T)$ after $T=100000$ and the hypothetical next time $t=T+1$. No round 100,001 is claimed to have occurred.

### 6. Mathematical intuition

For fixed-size Bernoulli data, variability of a sample mean involves $p(1-p)/n$, whereas canonical UCB1's radius contains no such variance term. This explains why the general bounded-reward bound can be conservative here. A standard deviation and a multi-time confidence radius are different objects; do not compare them as equal-coverage intervals or use a fixed-size bound at a random adaptive sample size without further justification.

The unequal bonuses create a balancing feedback: sampling a high-index arm lowers its bonus, allowing another arm to become competitive. The resulting broad allocation is expected behavior of this optimistic rule at the displayed scale, not a coding error demonstrated by the ranking. UCB1's logarithmic expected-regret theorem is a qualified statement for fixed positive gaps; it does not assert dominance over Thompson or epsilon-greedy at every finite horizon.

### 7. Why this explanation is necessary

The audience should understand **why** the mechanisms yield different allocations, rather than conclude that UCB1 ignores observations, that every estimate remains zero, or that its mathematical guarantees are invalid.

### 8. Timing and priority

Allocate 90 seconds of oral time to B. A writes W4 concurrently. The speech gives the mechanism, parameter contrast, and allocation evidence. The full eight-arm table, exact subtraction, confidence-proof details, and any alternate horizon stay in Q&A/study material. The last page begins at 4:05.

## Slide 6 - Exploration sensitivity and conclusion

### 1. Purpose of this page

Explain the trade-off, accurately state the completed follow-up work, and give a scientifically bounded conclusion.

### 2. What to present verbally

Use the zero, 0.10, and 0.20 bars as examples. Epsilon zero is greedy, not Random. It may keep selecting an arm after a lucky first click. Positive epsilon supplies information, but fixed random exploration continues to sacrifice expected reward. Epsilon 0.10 is only the best tested fixed setting at this fitted horizon.

State briefly that the error bars describe mean-regret uncertainty across runs, conditional on fixed fitted CTRs. Then say the wider project has executed both actual two-item gap comparisons and historical resampling/refitting/inner simulations. Do not read “Follow-up” as entirely unimplemented future work.

The conclusion concerns probabilistic exploration mechanisms. A click is not a purchase, profit, or satisfaction. Context, nonstationarity, population uncertainty, and selection effects are not resolved by this calibrated stationary simulator.

### 3. What to point at on the slide

Point at epsilon 0, 0.10, 0.20, and the capped intervals once. Point at the conditional-scope sentence when concluding. The caption already gives 500 runs and 95% intervals; the speech should interpret them rather than repeat the entire caption.

### 4. What to write on the blackboard

A keeps W3/W4 visible without starting another derivation while B concludes. If asked in Q&A why fixed epsilon keeps paying regret, write

$$\mathbb E[\text{explicit-exploration loss per round}\mid\mathcal H]=\frac{\epsilon}{K}\sum_i\Delta_i.$$

For $K=8,\epsilon=0.10$ and a correct greedy choice, optimal selection probability is $0.9+0.1/8=0.9125$, so inferior selection probability is 0.0875. These are preparation calculations, not extra timed board work.

### 5. Explanation of notation

$\epsilon$ is deliberate random exploration probability. It is distinct from a reward gap $\Delta_i$ and from a confidence level. The black intervals estimate mean regret. Historical Wilson intervals estimate population CTRs under a sampling model; Thompson posteriors express learner uncertainty; UCB bonuses direct optimistic choices.

### 6. Mathematical intuition

The fixed-epsilon exploration contribution is positive for any inferior arm and grows linearly with the number of post-initialization rounds. It is a cost component, not the full regret. For two arms, $R_T=\Delta N_{\rm sub}(T)$: a smaller gap can increase identification difficulty while making each error cheaper. In E3, UCB1 makes fewer suboptimal pulls as the gap grows, yet incurs more cumulative regret; Thompson's regret decreases. Historical bootstrap changes the fitted world and reruns the learning process, rather than just drawing more simulations from the original world.

### 7. Why this explanation is necessary

It moves the ending from an instance-specific ranking to the project's probability lessons and prevents overclaiming either universal optimality or deployment validity.

### 8. Timing and priority

Allocate 45 seconds of oral time to B. Trade-off, epsilon zero versus Random, conditional mean intervals, completed follow-up scope, and the final limitation are essential. A supports without adding a competing explanation. E3/E4 numerical tables, bootstrap units, alternate eight-arm sets, and synthetic transformations stay in Q&A and later-report material. End at the final conclusion sentence, then take questions.

## Rehearsal and scope

Use the exact six slots in the revised script: 10, 35, 35, 75, 90, and 45 seconds, totaling 4:50. Parameter details and relative-bonus reasoning take priority over reading every number or curve crossing. Writing remains concurrent. Rehearse; the word-count estimate is not a measured performance. The current PDFs, TeX, results, code, existing Q&A, and other project documents remain unchanged by this revision.
