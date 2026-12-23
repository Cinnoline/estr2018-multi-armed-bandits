# Compact Probability and Algorithm Notes

Supporting mathematical reference for the ESTR2018 Multi-Armed Bandit project (aligned with [report/report_body.tex](../report/report_body.tex) and `src/mab_project/`).

## 1. Three Uncertainty Layers

1. **Historical CTR estimation:** Raw OBD data (`random/all/all.csv`, downloaded from https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv) yield empirical CTRs $\widehat{p}_i = s_i/n_i$ with plug-in standard error $\sqrt{\widehat{p}_i(1-\widehat{p}_i)/n_i}$. Marginal 95% Wilson intervals assume i.i.d. binary clicks per arm; they are not Bayesian posteriors, not simultaneous over all items, and not adjusted for exploratory arm selection or temporal/user dependence.
2. **Stationary Bernoulli reward process:** Conditioning on the fixed fitted vector $\widehat{\boldsymbol{p}} = (\widehat{p}_1,\dots,\widehat{p}_K)$, each arm $i$ has an i.i.d. reward stack $X_{i,1}, X_{i,2}, \dots \sim \mathrm{Bernoulli}(\widehat{p}_i)$, giving $\mathbb{E}[Y_t \mid \mathcal{H}_{t-1}, A_t] = \widehat{p}_{A_t}$ and $\mathbb{E}[Y_t] = \sum_i \widehat{p}_i \Pr(A_t = i)$. Generating fresh Bernoulli draws equals independent sampling *with replacement* from historical binary outcomes, supporting arbitrary horizons ($T = 100{,}000$ or $1{,}000{,}000$) without horizon exhaustion. This is a stationary data-calibrated simulation, not offline historical replay.
3. **Monte Carlo evaluation uncertainty:** Across $M$ independent simulation runs with outcomes $Z_1,\dots,Z_M$, we report pointwise approximate 95% Student-$t$ intervals $\bar{Z} \pm t_{M-1,0.975} s/\sqrt{M}$ alongside SD, median, and $q_{95}$ to expose heavy lock-in tails.

## 2. Cumulative Pseudo-Regret

With $\widehat{p}^* = \max_i \widehat{p}_i$, gaps $\Delta_i = \widehat{p}^* - \widehat{p}_i$, and pull counts $N_i(T) = \sum_{t=1}^T \mathbf{1}\{A_t = i\}$,

$$R_T = \sum_{t=1}^T (\widehat{p}^* - \widehat{p}_{A_t}) = \sum_{i=1}^K \Delta_i N_i(T), \qquad \mathbb{E}[R_T] = \sum_{i=1}^K \Delta_i \mathbb{E}[N_i(T)].$$

Pseudo-regret is nonnegative and depends only on the random action sequence, distinct from realized loss $L_T = T\widehat{p}^* - \sum_{t=1}^T Y_t = R_T - \sum_{t=1}^T (Y_t - \widehat{p}_{A_t})$, which adds reward noise and can be negative although $\mathbb{E}[L_T] = \mathbb{E}[R_T]$. Every simulation batch verifies both sides of the count-regret identity within $10^{-7}$.

## 3. Reference and $\epsilon$-Greedy Policies

All policies initialize by pulling each arm once in randomized order ($t=1,\dots,K$) and break empirical ties uniformly thereafter.

- **Uniform Random:** $\mathbb{E}[R_T] = T \sum_{i=1}^K \Delta_i / K$ (`634.90` at $T=100{,}000$ on the eight OBD arms).
- **Fixed $\epsilon$-greedy:** Explores uniformly over all $K$ arms with probability $\epsilon$ and otherwise plays $\arg\max_i \widehat{\mu}_i$. Ongoing random exploration imposes a linear lower bound of $(\epsilon/K)\sum_i \Delta_i$ per post-init round (`63.49` clicks at $T=100\text{k}$, `634.9` at $T=1\text{M}$ for $\epsilon=0.10$) and caps optimal-arm selection at $1 - \epsilon + \epsilon/K$ (`0.9125` for $K=8$, `0.95` for $K=2$). Pure greedy ($\epsilon=0$) uses click feedback but suffers extreme lock-in dispersion.
- **Decreasing $\epsilon$-greedy:** Uses the round-dependent schedule inspired by Auer et al. (2002):

$$\epsilon_t = \min\!\left(1,\; \frac{c_{\mathrm{d}} K}{t}\right),$$

where $t$ is the current round, $K$ is the number of arms, and $c_{\mathrm{d}} > 0$ is a decay constant (subscript $\mathrm{d}$ distinguishes it from $c$-UCB's $c$). For $t \le c_{\mathrm{d}} K$, $\epsilon_t = 1$ (pure uniform warm-up averaging $\approx c_{\mathrm{d}}$ pulls per arm); for $t > c_{\mathrm{d}} K$, $\epsilon_t = c_{\mathrm{d}}K/t$ decays harmonically so expected total random pulls grow logarithmically as $\sum_{t=1}^T \epsilon_t \approx c_{\mathrm{d}}K\bigl(1 + \ln\frac{T}{c_{\mathrm{d}}K}\bigr)$. Theoretical logarithmic regret requires $c_{\mathrm{d}} \propto 1/\Delta_{\min}^2$, so an arbitrary small $c_{\mathrm{d}}$ risks premature lock-in.

## 4. Hoeffding's Inequality, Canonical UCB1, and Parameterized $c$-UCB

For $n$ fixed-size i.i.d. rewards in $[0,1]$, Hoeffding's inequality gives

$$\Pr(|\widehat{\mu}_{i,n} - \widehat{p}_i| \ge \eta) \le 2 e^{-2n\eta^2}, \qquad r(n,\delta) = \sqrt{\frac{\ln(2/\delta)}{2n}}.$$

Setting the one-sided tail $e^{-2nr^2} = t^{-4}$ yields **canonical UCB1** (Auer et al., 2002):

$$A_t \in \arg\max_i \left\{ \widehat{\mu}_{i, N_i(t-1)} + \sqrt{\frac{2\ln t}{N_i(t-1)}} \right\}.$$

Because $N_i(t-1)$ is adaptive, unioning over i.i.d. stack sizes $n \le t$ and $K$ arms bounds two-sided round-$t$ failure by $2Kt^{-3}$ (summable in $t$). Theorem 1 of Auer et al. (2002) proves $\mathbb{E}[R_T] \le 8 \sum_{\Delta_i > 0} (\ln T)/\Delta_i + (1 + \pi^2/3)\sum_i \Delta_i$.

**Scale mismatch and parameterized $c$-UCB (E5):** Hoeffding uses the worst-case $[0,1]$ variance proxy $\sigma_{\max}^2 = 1/4$, ignoring actual Bernoulli variance $\widehat{p}_i(1-\widehat{p}_i) \in [0.00081, 0.01013]$ (which is 25–308 times smaller). Scaling the confidence bonus by $c > 0$ (Sutton & Barto, 2018) gives **$c$-UCB**:

$$A_t \in \arg\max_i \left\{ \widehat{\mu}_{i, N_i(t-1)} + c\sqrt{\frac{\ln t}{N_i(t-1)}} \right\}.$$

Setting $c = \sqrt{2}$ recovers canonical UCB1 (equivalently $\alpha = 2c^2$ in $\alpha$-UCB; Bubeck & Cesa-Bianchi, 2012). This rule is distinct from Auer et al.'s variance-adaptive *UCB1-Tuned*. Matching the standard-deviation ratio $2\sqrt{\widehat{p}_i(1-\widehat{p}_i)} \in [0.057, 0.201]$ places the natural low-CTR scale near $c \approx 0.05$–$0.20$; smaller $c$ forfeits worst-case $[0,1]$ guarantees and risks bimodal lock-in ($c \le 0.03$).

## 5. Beta–Bernoulli Thompson Sampling

Independent conjugate priors $p_i \sim \mathrm{Beta}(\alpha_i, \beta_i)$ updated by observed clicks $s_i$ and non-clicks $f_i$ yield independent posteriors

$$p_i \mid \mathcal{H}_t \sim \mathrm{Beta}(\alpha_i + s_i,\; \beta_i + f_i).$$

Starting from uniform $\mathrm{Beta}(1,1)$, Thompson Sampling draws one plausible mean probability $\theta_i \sim \mathrm{Beta}(1+s_i, 1+f_i)$ per arm and plays $\arg\max_i \theta_i$ (Russo et al., 2018). As non-clicks accumulate in $\beta_i$, posterior variance automatically shrinks to the rare-click scale without manual scale tuning.

## 6. Two-Arm Gap Sensitivity (E3) and Nested Bootstrap (E4)

- **E3:** On two-arm subsets $(\mathrm{arm}_1, \mathrm{arm}_2) \in \{(60, 47), (60, 37), (60, 71)\}$, $R_T = \Delta N_{\mathrm{sub}}(T)$. Widening $\Delta$ always eases identification (lowering $N_{\mathrm{sub}}$), yet raises finite-horizon regret whenever the error-cost increase $\Delta$ outweighs the reduction in $N_{\mathrm{sub}}$ (as observed for canonical UCB1 and ceiling-limited fixed $\epsilon=0.10$, whereas Thompson Sampling and scaled $c$-UCB reduce both monotonically). Competitor Bernoulli variance also varies across real items.
- **E4:** Within-arm binary bootstrapping is exact via $s_i^{(b)} \sim \mathrm{Binomial}(n_i, \widehat{p}_i)$, $p_i^{(b)} = s_i^{(b)}/n_i$. A 20,000-draw diagnostic quantifies best-arm stability conditional on the eight chosen items, while a nested $B=20$ outer worlds $\times M=50$ inner runs design ($T=50{,}000$) evaluates outer-world conditional mean regret separately from inner Monte Carlo SE.

## References

- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time analysis of the multiarmed bandit problem*. Machine Learning, 47:235–256.
- Bubeck, S., & Cesa-Bianchi, N. (2012). *Regret analysis of stochastic and nonstochastic multi-armed bandit problems*. Foundations and Trends in Machine Learning, 5(1):1–122.
- Lattimore, T., & Szepesvári, C. (2020). *Bandit Algorithms*. Cambridge University Press.
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). *A tutorial on Thompson Sampling*. Foundations and Trends in Machine Learning, 11(1):1–96.
- Saito, Y., Aihara, S., Matsutani, M., & Narita, Y. (2020). *Open Bandit Dataset and Pipeline*. arXiv:2008.07146.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed., Ch. 2). MIT Press.
