# Supporting Numerical Diagnostics: E1-long ($T=1{,}000{,}000$) and UCB1 Endpoint State

This document summarizes the reproducible long-horizon extension of **Experiment E1** (**E1-long**) and the saved single-run UCB1 index-equality diagnostic referenced in Appendix A.2 of [report/report_body.tex](../report/report_body.tex).

## 1. Reproducible E1-long Cohort ($T = 1{,}000{,}000$, $M = 64$)

- **Parent experiment:** Experiment **E1** (core strategy comparison on the eight OBD position-2 arms `[71, 74, 16, 76, 53, 37, 47, 60]`).
- **Runner:** `python3 experiments/run_experiments.py --profile full --experiments E1_long` (equivalently `python3 experiments/long_horizon.py --profile full`).
- **Saved machine-readable outputs:**
  - [results/data/full/E1_long.json](../results/data/full/E1_long.json)
  - [results/data/full/E1_long_summary.csv](../results/data/full/E1_long_summary.csv)
  - [results/data/full/E1_long_checkpoints.csv](../results/data/full/E1_long_checkpoints.csv)
- **Figures:** [results/figures/full/long_horizon.png](../results/figures/full/long_horizon.png) and Appendix Figure A2 ([report/figures/figA2_long_horizon.pdf](../report/figures/figA2_long_horizon.pdf)).
- **Protocol:** Same fitted probabilities (`data/processed/environment.json`), master seed `20182760`, deterministic SHA-256 per-policy seeds (`full:E1_long:<policy>`), separated policy/reward RNGs, and $M = 64$ independent runs through $T = 1{,}000{,}000$. Checkpoints within each policy share trajectories and are correlated; count-based regret identities are asserted within $10^{-7}$ at every snapshot.

### Checkpoint Summary (from `results/data/full/E1_long_checkpoints.csv`)

| Horizon $T$ | Policy | Mean $R_T$ [95% $t$-CI] | $R_T / T$ | Arm-60 Share (%) | Bonus (Item 47) | Bonus (Item 60) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 100,000 | UCB1 ($c=\sqrt{2}$) | 593.56 [592.47, 594.65] | 0.005936 | 16.87 | 0.04168 | 0.03696 |
| 200,000 | UCB1 ($c=\sqrt{2}$) | 1,150.39 [1,148.27, 1,152.50] | 0.005752 | 18.99 | 0.03012 | 0.02536 |
| 300,000 | UCB1 ($c=\sqrt{2}$) | 1,682.55 [1,679.33, 1,685.78] | 0.005609 | 20.68 | 0.02489 | 0.02017 |
| 500,000 | UCB1 ($c=\sqrt{2}$) | 2,684.14 [2,678.58, 2,689.70] | 0.005368 | 23.59 | 0.01959 | 0.01492 |
| 1,000,000 | UCB1 ($c=\sqrt{2}$) | 4,880.03 [4,870.28, 4,889.78] | 0.004880 | 29.78 | 0.01431 | 0.00963 |
| 100,000 | Fixed $\epsilon=0.10$ | 146.07 [117.78, 174.37] | 0.001461 | 76.88 | — | — |
| 300,000 | Fixed $\epsilon=0.10$ | 274.13 [244.65, 303.62] | 0.000914 | 86.40 | — | — |
| 1,000,000 | Fixed $\epsilon=0.10$ | 718.66 [689.13, 748.19] | 0.000719 | 89.79 | — | — |
| 100,000 | Thompson Sampling | 67.67 [64.88, 70.45] | 0.000677 | 89.77 | — | — |
| 300,000 | Thompson Sampling | 81.87 [78.94, 84.80] | 0.000273 | 95.85 | — | — |
| 1,000,000 | Thompson Sampling | 96.89 [93.71, 100.08] | 0.000097 | 98.52 | — | — |
| 100,000 | $c$-UCB ($c=0.05$) | 27.61 [24.66, 30.55] | 0.000276 | 95.77 | 0.00660 | 0.00055 |
| 300,000 | $c$-UCB ($c=0.05$) | 31.12 [28.19, 34.04] | 0.000104 | 98.41 | 0.00646 | 0.00033 |
| 1,000,000 | $c$-UCB ($c=0.05$) | 34.03 [31.25, 36.80] | 0.000034 | 99.48 | 0.00625 | 0.00019 |

### Final-10% Optimal-Arm Selection at $T = 1{,}000{,}000$ ($M = 64$)

- **UCB1 ($c=\sqrt{2}$):** `40.17%` [39.54%, 40.79%]
- **Fixed $\epsilon=0.10$:** `91.25%` [91.23%, 91.27%] (matches the exact theoretical ceiling $1 - \epsilon + \epsilon/K = 91.25\%$)
- **Thompson Sampling ($\mathrm{Beta}(1,1)$):** `99.80%` [99.77%, 99.82%]
- **$c$-UCB ($c=0.05$):** `99.94%` [99.90%, 99.99%]

### Key Takeaway

E1-long verifies three theoretical predictions simultaneously:
1. Canonical UCB1 is **not buggy or stuck** — its per-round regret rate drops monotonically (`0.005936 -> 0.004880`), Arm-60 cumulative share rises from `16.87%` to `29.78%` (`40.17%` in the final 10%), and its bonuses shrink (`0.04168 -> 0.01431` on Item 47). Yet because the relative bonus advantage (`0.01431 - 0.00963 = 0.00468`) still nearly cancels $\Delta_{\min} = 0.00474$, it incurs `4,880` clicks of regret by $1\text{M}$ rounds.
2. Fixed $\epsilon=0.10$ grows **linearly** (~`63.5` clicks per `100k` rounds once converged to its `91.25%` ceiling), diverging far above Thompson Sampling (`718.66` vs. `96.89`) while still outperforming canonical UCB1 by nearly 7 times at $1\text{M}$ rounds.
3. Both Thompson Sampling (`+29.22` clicks from `100k` to `1M`) and $c$-UCB at $c=0.05$ (`+6.42` clicks from `100k` to `1M`) exhibit flat logarithmic scaling.

## 2. E1 Canonical UCB1 Single-Run Endpoint Diagnostic (Replication 0, $T = 100{,}000$)

From the saved `results/data/full/E1.json` record for canonical UCB1 (replication `0`, next-round index evaluated at $t = 100{,}001$):

| Item ID | 71 | 74 | 16 | 76 | 53 | 37 | **47** | 60* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pulls $N_i$ | 10,736 | 11,026 | 11,353 | 11,716 | 12,231 | 12,505 | **13,569** | 16,864 |
| Clicks $s_i$ | 9 | 16 | 24 | 33 | 46 | 53 | **81** | 172 |
| Empirical mean $\widehat{\mu}_i$ | 0.000838 | 0.001451 | 0.002114 | 0.002817 | 0.003761 | 0.004238 | **0.005969** | 0.010199 |
| UCB1 bonus $b_i$ | 0.046311 | 0.045698 | 0.045035 | 0.044332 | 0.043389 | 0.042911 | **0.041194** | 0.036951 |
| Total index $U_i$ | 0.047150 | 0.047149 | 0.047149 | 0.047149 | 0.047150 | 0.047149 | **0.047164** | 0.047150 |

Although Item 60 leads Item 47 in empirical mean by `+0.004230`, Item 47's larger exploration bonus (`+0.004243` higher) pushes Item 47's total index slightly ahead (`0.047164 > 0.047150`), keeping all eight arms tied near `0.04715`.
