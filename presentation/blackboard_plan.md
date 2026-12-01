# Concurrent blackboard plan — parameters and UCB1 mechanism

Use with [script.md](script.md), [speaker_notes.md](speaker_notes.md), and [the worked text illustration](ucb1_exploration_bonus_illustration.txt). The finalized six-slide PDF is unchanged. No experiment is rerun and no extra decision is simulated.

## Roles and timing

A speaks on pages 1–4, 0:00–2:35. B speaks on pages 5–6, 2:35–4:50. The non-speaking partner writes. Writing is **concurrent with speech**, never an added silent block. Slots are 10, 35, 35, 75, 90, and 45 seconds. The page-5 explanation gets 90 seconds; page 6 starts at 4:05.

Leave the left two-thirds for UCB1 and the worked comparison. Reserve the upper right for calibration and Beta updating. Write large enough to read from the back. Do not copy the title or the already displayed regret formula. If writing falls behind, drop an optional label rather than stop the speaker.

## Pages 1–2

A defines the problem before the application. B leaves the board clear. Exploitation means choosing the highest **current estimate** of expected reward; it does not mean knowing the best arm.

## W1 — Historical calibration, during page 3

**B writes; A speaks. Upper right, about 8 seconds concurrent.**

$$\widehat p_i=\frac{\text{historical clicks}_i}{\text{historical impressions}_i}.$$

Start when A introduces the dataset. The ratio defines a fixed simulator probability, not the reward or the learner's current mean. Do not list all eight ratios. W1 is optional if board access is slow.

## W2 — Actual Thompson parameters, early page 4

**B writes; A speaks. Below W1, about 15 seconds concurrent.**

$$\alpha_0=\beta_0=1,$$
$$p_i\mid D_i\sim\operatorname{Beta}(1+s_i,1+f_i).$$

Optional short labels: `s = simulated clicks`, `f = simulated non-clicks`. One click adds to alpha; one non-click adds to beta. Initial pulls are included in those counts. These are learner observations, not historical calibration counts. The sampled quantity is a candidate probability; the actual reward remains Bernoulli 0/1.

Finish before A reaches Thompson's update explanation. Skip the density and normalizing constant. Prior Beta(1,1) is actual; Beta(1,100) is not the implemented prior.

## W3 — Actual UCB1 rule and reward, next in page 4

**B writes; A speaks. Upper left, about 25 seconds concurrent.**

$$U_i(t)=\overline X_i(t-1)+\underbrace{\sqrt{\frac{2\ln t}{N_i(t-1)}}}_{\text{bonus}},$$

```text
reward X = 0 or 1
```

Circle the 2 and, if time permits, label it `fixed`. Natural logarithm; previous-pull counts; current empirical reward mean. There is no tuned coefficient, no UCB1 epsilon, and no Beta prior. In the alternative convention $c\sqrt{\ln t/N_i}$, $c=\sqrt2$.

Every arm has a nonzero count because of the shared one-pull-per-arm initialization. Low CTR does not change the reward support to a small interval: a click still equals one. Finish both W2/W3 before the 2:35 handover. B then presents using the prepared equations.

## W4 — How the bonus changes a ranking, beginning page 5

**A writes; B speaks. Directly below W3, about 25–30 seconds concurrent.**

Write these two rows with aligned columns:

```text
Saved run, 100k endpoint (next-index diagnostic)
47: 0.005969 + 0.041194 = 0.047164
60: 0.010199 + 0.036951 = 0.047150
      mean       bonus        UCB
```

Start as B reads the endpoint comparison. Finish before B says “In the saved data,” then step aside. B first points at the means (60 is higher), then the bonuses (47 is higher), then the total scores (47 is slightly higher).

These rows use the **first saved UCB1 replication**, not a mixture of means across runs. They evaluate the index from the saved counts after 100,000 decisions, using the same `log(T+1)` endpoint diagnostic as the current code. No new action or reward is generated; the plotted experiment still has 100,000 rounds. All eight indices have been checked, and arm 47 has the largest diagnostic index. The illustration contains the full table.

The bonus advantage of 47 is 0.004243, slightly larger than its empirical-mean disadvantage of 0.004230. Thus the weaker fitted arm still looks more optimistic to UCB1. The fixed fitted gap, 0.004743, is a different quantity from this one run's empirical mean difference.

**Essential explanation:** a large identical bonus would cancel from the ranking. What matters is the *difference* in bonuses caused by unequal counts. Do not say “0.04 exceeds the CTR, therefore UCB1 must pick the wrong arm.”

## Page 6

B concludes. A keeps W3/W4 visible without a new derivation. Do not compete with the epsilon chart or its error bars. End the marked speech at 4:50 target, then take questions.

## Q&A-only equations and answers

Write only what the question requires; these are outside the timed speech.

- **Relative optimism:** $U_{47}-U_{60}=(\overline X_{47}-\overline X_{60})+(b_{47}-b_{60})=-0.004229752+0.004242883=0.000013131>0$.
- **Reward versus mean:** $X\in\{0,1\}$; $\mathbb E[X\mid A=i]=\widehat p_i$. UCB1 receives the first, not the hidden second and not regret.
- **Thompson parameters:** $\alpha=1+s$, $\beta=1+f$; sample $\widetilde p_i\sim\mathrm{Beta}(\alpha_i,\beta_i)$ and choose its largest value. A non-click is evidence, not missing data.
- **Fixed epsilon:** 10% uniform exploration and 90% greedy after initialization. If the greedy leader is correct, the best-arm probability is $0.9+0.1/8=0.9125$, not exactly 0.90; the exploration branch can also choose it.
- **Fixed exploration cost:** $\mathbb E[\Delta_{A_t}\mathbf1\{\mathrm{explore}\}\mid\mathcal H_{t-1}]=\epsilon\sum_i\Delta_i/K$. It is a component of regret, not total regret.
- **CTR uncertainty:** $\widetilde c_i\sim\mathrm{Binomial}(n_i,\widehat p_i)$, $\widetilde p_i=\widetilde c_i/n_i$. Refit the environment and rerun policies; historical $n_i$ is different from simulated $N_i(t)$.
- **Mean-regret interval:** $\overline R\pm t_{.975,499}s_R/\sqrt{500}$, conditional on fitted CTRs. It is not the UCB bonus, a Wilson CTR interval, or a 95% range of single-run outcomes.

The full parameter answers are in the revised script/notes. Existing gap construction and other Q&A files remain unchanged.
