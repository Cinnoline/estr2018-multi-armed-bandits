"""Author the guided OBD notebook. No final report generation."""
from pathlib import Path
import platform
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Multi-Armed Bandits: Exploration, Exploitation, and Regret
ESTR2018: Probability for Engineers. **Team members: [Student 1], [Student 2].**

This notebook guides a real-data-calibrated stationary Bernoulli investigation. It uses the Open Bandit Dataset (OBD), campaign `all`, declared logging policy `random`, raw position **2**, and the eight items fixed in `data/scripts.ipynb`.

**RQ1:** How do exploration strategies differ? **RQ2:** How much exploration is useful? **RQ3:** How do reward gaps and uncertainty affect identification and regret?

Run cells in order from a fresh kernel. By default we load executed full results, reproduce small correctness examples, and display all shared figures. Set `RECOMPUTE=True` to rerun E1-E5 and E1_long; `PROFILE='quick'` gives a short development run, while `'full'` reproduces the primary experiment budgets. Raw data are downloaded from Hugging Face (`https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv`). Historical CTRs are estimates. The simulated reward process treats the fitted probabilities as fixed. This is not offline replay or deployment.
""")
code("""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image, Markdown

ROOT=Path.cwd()
if not (ROOT/'src/mab_project').is_dir(): ROOT=ROOT.parent
assert (ROOT/'data/processed/environment.json').exists(), 'Run data/preprocessing/preprocess_obd.py first.'
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'experiments'))
from mab_project.algorithms import PolicySpec
from mab_project.simulation import simulate
from mab_project.metrics import fixed_exploration_slope
from mab_project.plotting import dataset_figures,experiment_figures
from run_experiments import run

PROFILE='full'
RECOMPUTE=False
if RECOMPUTE:
    run(PROFILE)
    dataset_figures(ROOT/'data/processed',ROOT/'results/figures/dataset')
    experiment_figures(ROOT,PROFILE)
env=json.loads((ROOT/'data/processed/environment.json').read_text())
data={e:json.loads((ROOT/f'results/data/{PROFILE}/{e}.json').read_text()) for e in ['E1','E1_long','E2','E3','E4','E5']}
def figure(stem, dataset=False):
    directory='dataset' if dataset else PROFILE
    display(Image(filename=str(ROOT/f'results/figures/{directory}/{stem}.png')))
print('Profile:',PROFILE,'; master seed:',data['E1']['metadata']['configuration']['master_seed'])
print('Raw SHA-256:',env['raw_sha256'])
print('Evaluation:',data['E1']['metadata']['evaluation'])
""")
md(r"""
## 1. Reproducing the manual data selection

Preprocessing reads five necessary columns in chunks. It reconstructs the minimum-impressions (1000), minimum-clicks (5), and rounded-quantile procedure preserved in the original notebook, then verifies the fixed IDs and reference counts. Position 1 has the largest aggregate CTR; the selection cell deliberately filters `position==2`, which we preserve.

The generated probabilities come from counts in the raw CSV, not the rounded checkpoints. The raw file has no policy column: random/all provenance is declared by the user, corroborated by constant 0.0125 propensity scores and exact count matches. This is not independent proof of file origin.
""")
code("""
positions=pd.read_csv(ROOT/'data/processed/position_statistics.csv')
selected=pd.read_csv(ROOT/'data/processed/selected_arms.csv')
assert selected.item_id.tolist()==[71,74,16,76,53,37,47,60]
np.testing.assert_allclose(selected.ctr,selected.clicks/selected.impressions)
display(positions)
display(selected[['item_id','impressions','clicks','ctr','ctr_low','ctr_high','gap','rank']])
print('Selected totals:',int(selected.impressions.sum()),'impressions;',int(selected.clicks.sum()),'clicks')
print('Best fitted item:',env['best_arm'],'; best-arm probability gap:',env['best_arm_gap'])
figure('ctr_wilson',dataset=True)
figure('historical_counts',dataset=True)
figure('ctr_precision',dataset=True)
""")
md(r"""
## 2. Probability model and historical uncertainty

For fitted $\widehat p_i=s_i/n_i$, generate independent reward stacks $X_{i,u}\sim\mathrm{Bernoulli}(\widehat p_i)$. Conditional on past observations and the selected action,

$$E[Y_t\mid H_{t-1},A_t]=\widehat p_{A_t},\qquad E[Y_t]=\sum_i\widehat p_iP(A_t=i).$$

The observed $Y_t$ is 0 or 1; its expected value is a probability. Historical Bernoulli sampling with replacement is distributionally identical to this model, so the simulation horizon can exceed 45,505 historical impressions. Sampling without replacement would change the process and is not used.

Historical CTR standard error is approximately $\sqrt{\widehat p_i(1-\widehat p_i)/n_i}$. Wilson intervals are marginal approximate repeated-sampling intervals. They do not state posterior probabilities, simultaneously cover every item, or correct selection using the same data. Only 5-58 clicks are observed per selected item, and real user/time dependence may violate an i.i.d. historical model.

## 3. Algorithms, Hoeffding, and Bayesian updating

All policies initially pull every arm once in random order. This is an explicit experimental convention; empirical ties break uniformly. Policies receive no probability vector. Reward and policy generators are separate, and algorithms are evaluated using independent streams.

- **Random:** choose uniformly.
- **Fixed epsilon-greedy:** explore uniformly among all items with probability epsilon, otherwise maximize the empirical mean.
- **Decreasing epsilon:** use $\epsilon_t=\min(1,cK/t)$; arbitrary c does not guarantee logarithmic regret.
- **Canonical UCB1:** maximize $\bar X_{i,N_i(t-1)}+\sqrt{2\ln(t)/N_i(t-1)}$.
- **$c$-UCB (scaled exploration bonus):** maximize $\bar X_{i,N_i(t-1)}+c\sqrt{\ln(t)/N_i(t-1)}$ for $c>0$ ($c=\sqrt{2}$ recovers canonical UCB1; distinct from Auer et al.'s variance-adaptive UCB1-Tuned).
- **Thompson Sampling:** independently sample plausible mean probabilities from Beta posteriors and choose their maximum.

Hoeffding gives $P(|\bar X_{i,n}-\widehat p_i|\geq r)\leq2e^{-2nr^2}$ at a fixed i.i.d. sample size n. Setting the **one-sided** bound to $t^{-4}$ recovers the UCB1 bonus. Adaptive counts require a union over possible counts, rather than naive conditioning on a random sample size. The logarithmic expected-regret guarantee assumes independent stationary bounded rewards and fixed positive gaps; finite plots do not prove it or guarantee a finite-horizon ranking.

With independent Beta(1,1) priors, $p_i\mid H_t\sim\mathrm{Beta}(1+s_i,1+f_i)$. Only the selected posterior updates. Posterior draws represent uncertain **means**, not a posterior expectation or the next Bernoulli reward.
""")
code("""
# Fresh computations, not loaded results: tied means imply zero regret;
# fixed seeds reproduce the complete record, including action counts.
for kind, kw in [('random',{}),('fixed',{}),('decreasing',{}),('ucb1',{}),('c_ucb',{'ucb_c':0.05}),('thompson',{})]:
    r=simulate([0.01,0.01],PolicySpec(kind,kind,**kw),100,16,42)
    assert r['final']['regret']['mean']==0
args=([0.001,0.01],PolicySpec('UCB1','ucb1'),500,32,123)
assert simulate(*args)==simulate(*args)
print('Fresh equal-mean and reproducibility checks passed.')
""")
md(r"""
## 4. Metrics and Monte Carlo uncertainty

Define $\widehat p^*=\max_i\widehat p_i$ and $\Delta_i=\widehat p^*-\widehat p_i$. The primary metric is cumulative pseudo-regret,

$$R_T=\sum_t(\widehat p^*-\widehat p_{A_t})=\sum_i\Delta_iN_i(T).$$

This is random through the chosen actions. Realization-based loss $T\widehat p^*-\sum_tY_t$ includes additional reward noise and can be negative; expectations agree but random variables differ. The implementation checks both pseudo-regret calculations. It also records average observed reward, cumulative optimal fraction, disjoint-window optimal selection, and final-10% optimal fraction separately.

Across M independent runs, intervals are $\bar Z\pm t_{M-1,0.975}s/\sqrt M$. These are **pointwise approximate Monte Carlo intervals for mean performance**, not historical CTR uncertainty or UCB's internal bounds. Checkpoints are correlated within trajectories. Skewed failures can weaken coverage; standard deviations and quantiles are retained. No formal significance test or simultaneous-band claim is made.

## 5. RQ1 / E1: Main algorithm comparison (and E1-long extension to 1,000,000 rounds)

Full E1 budget: 500 replications, 100,000 decisions, fixed eight-item vector. Its reproducible long-horizon extension **E1-long** (`experiments/long_horizon.py`, 64 replications, $T=1{,}000{,}000$) verifies that canonical UCB1 learns gradually ($R_T/T$ declines and Arm-60 share rises) while fixed $\epsilon=0.10$ grows linearly and Thompson Sampling / $c$-UCB ($c=0.05$) flatten logarithmically.
""")
code("""
main=data['E1']['records']['eight_obd_arms']
rows=[]
for name,r in main.items():
    f=r['final'];s=f['regret']
    rows.append({'policy':name,'mean_regret':s['mean'],'95%_low':s['low'],'95%_high':s['high'],
                 'sd':s['sd'],'median':f['regret_quantiles'][2],
                 'average_reward':f['average_reward']['mean'],'late_optimal':f['late_optimal']['mean']})
display(pd.DataFrame(rows))
figure('main_regret');figure('main_learning');figure('arm_allocation')
""")
md(r"""
**Mechanism:** UCB1's canonical distribution-free bonuses remain large relative to these rare-click CTR differences, so it distributes substantial effort across inferior items. Its theoretical guarantee does not promise the best finite-horizon constant. Thompson Sampling uses the Bernoulli likelihood directly. Fixed/decreasing greedy policies may preserve wrong early rankings, making their across-run distributions skewed. Main-instance rankings are conditional on the fitted vector and budget.
""")
code("""
for name in ['Random','UCB1','Thompson Sampling']:
    r=main[name]
    print(name,'best-item allocation:',r['final']['allocation']['mean'][-1],
          '; final bonus if UCB used:',r['final']['ucb_bonus_if_used']['mean'][-1])
p=np.array(env['probabilities'])
print('Random analytic expected regret:',next(iter(main.values()))['horizon']*(p.max()-p).mean())
# Prefix comparisons share trajectories, so these checkpoint estimates are correlated.
checkpoints=[t for t in [1000,10000,50000,100000] if t<=next(iter(main.values()))['horizon']]
display(pd.DataFrame([{'round':t,**{name:r['curves']['regret']['mean'][r['rounds'].index(t)] for name,r in main.items()}} for t in checkpoints]))
display(pd.read_csv(ROOT/f'results/data/{PROFILE}/E1_long_checkpoints.csv'))
figure('long_horizon')
""")
md(r"""
## 6. RQ2 / E2: Exploration intensity

Same fitted vector, horizon, and number of runs. Fixed epsilon in {0,0.01,0.03,0.10,0.20}; decreasing c in {10,100,1000}. E2 uses independent seeds, so its epsilon 0.10 mean need not exactly equal E1. The primary baseline is not chosen post-hoc from a favorable curve.

For positive fixed epsilon, forced exploration contributes $\epsilon\sum_i\Delta_i/K$ expected loss per post-initialization round. Too little exploration can leave empirical estimates at zero except for an early lucky inferior item. Too much exploration keeps incurring reward loss after identifying the best fitted item. Arbitrary decreasing schedules do not guarantee a logarithmic rate.
""")
code("""
policies=data['E2']['records']['eight_obd_arms']
rows=[]
for name,r in policies.items():
    f=r['final']
    rows.append({'setting':name,'mean_regret':f['regret']['mean'],'sd':f['regret']['sd'],
                 'late_optimal':f['late_optimal']['mean'],'forced_explore_pulls':f['exploration_pulls']['mean'],
                 'exploration_regret':f['exploration_regret']['mean'],'greedy_error_count':f['exploitation_errors']['mean']})
display(pd.DataFrame(rows))
figure('epsilon_sensitivity');figure('decreasing_sensitivity')
print('Fixed epsilon 0.10 unavoidable exploration slope:',fixed_exploration_slope(p,0.1))
""")
md(r"""
**Interpretation:** This is sensitivity on one selected environment, not generalizable hyperparameter optimization. Look at both average performance and variability; a small median with a large mean indicates that poor runs matter.

## 7. RQ3 / E3: Actual reward-gap sensitivity

The fitted best item 60 is paired with 47, 37, and 71 as ordered tuples `(60, 47)`, `(60, 37)`, and `(60, 71)` across core baselines plus scaled $c$-UCB ($c\in\{0.05,0.10\}$). These are actual subset probabilities, not transformed CTRs. Changing the competing item also changes its Bernoulli variance. This prevents a pure causal interpretation of gap alone.

For two arms, $R_T=\Delta N_{sub}(T)$. A smaller gap makes identification harder but also reduces loss per mistaken selection. Regret need not be monotone as a function of difficulty.
""")
code("""
rows=[]
for pair,records in data['E3']['records'].items():
    for name,r in records.items():
        delta=abs(r['probabilities'][0]-r['probabilities'][1])
        sub=np.array(r['replicate_final']['counts'])[:,1]
        np.testing.assert_allclose(np.array(r['replicate_final']['regret']),delta*sub,atol=1e-7)
        rows.append({'items':pair,'policy':name,'gap':delta,'inferior_pulls':sub.mean(),
                     'regret':r['final']['regret']['mean'],'late_optimal':r['final']['late_optimal']['mean']})
display(pd.DataFrame(rows));figure('gap_sensitivity')
""")
md(r"""
## 8. RQ3 / E4: Historical uncertainty and nested bootstrap

Wilson intervals and relative SE describe uncertainty before simulation. For the selected binary samples, resampling observations with replacement gives exactly $s_i^*\sim\mathrm{Binomial}(n_i,\widehat p_i)$ and a fitted alternative probability $p_i^*=s_i^*/n_i$.

The cheap CTR diagnostic uses 20,000 outer vectors. Nested policy comparisons use **20 outer vectors and 50 inner runs per vector/policy**, with T=50,000 in full mode. Each conditional inner mean/SE is saved. Outer-mean intervals use outer environments as units, not pooled inner runs. Their spread still contains finite inner Monte Carlo noise. This is a sensitivity analysis conditional on selecting these arms, not a posterior probability, complete population confidence assessment, or selection-bias correction.
""")
code("""
e4=data['E4']
print('Nested design:',e4['outer'],'outer vectors x',e4['inner'],'inner runs; T=',e4['horizon'])
display(pd.DataFrame({'item_id':e4['arm_ids'],'bootstrap_best_frequency':e4['bootstrap_best_arm_frequency']}))
display(pd.DataFrame([{'policy':name,'mean_over_outer_vectors':r['mean_over_bootstrap_environments']['mean'],
                      'outer_5%':r['outer_distribution_quantiles'][0],
                      'outer_median':r['outer_distribution_quantiles'][1],
                      'outer_95%':r['outer_distribution_quantiles'][2]} for name,r in e4['policies'].items()]))
print('Fraction of sampled outer vectors where TS mean regret < UCB1 mean regret:',e4['fraction_outer_thompson_lower_mean'])
print('Fraction where c-UCB (0.05) < UCB1:',e4['fraction_outer_cucb005_lower_than_ucb1'],
      '| c-UCB (0.05) < TS:',e4['fraction_outer_cucb005_lower_than_thompson'])
figure('ctr_bootstrap_sensitivity')
""")
md(r"""
## 9. RQ1/RQ2 / E5: $c$-UCB exploration-coefficient sensitivity

Canonical UCB1 sets $c=\sqrt{2}$ inside $\widehat\mu_{i,N_i(t-1)}+c\sqrt{\ln(t)/N_i(t-1)}$, derived from Hoeffding's worst-case $[0,1]$ variance proxy $1/4$. At OBD CTRs ($\widehat p_i\le 1.024\%$), actual Bernoulli variance $\widehat p_i(1-\widehat p_i)\le 0.0101$ is 25 times smaller, so canonical bonuses remain large relative to $\Delta_{\min}=0.00474$. We test $c\in\{0.01,0.02,0.03,0.05,0.10,0.20,0.50,1.00,\sqrt{2}\}$ under the exact same 8-arm, 500-run, 100,000-round budget. We call this scaled-bonus policy **$c$-UCB** (following Sutton & Barto's parameterized UCB), distinct from Auer et al.'s variance-adaptive UCB1-Tuned.
""")
code("""
e5=data['E5']['records']['eight_obd_arms']
rows=[]
for name,r in sorted(e5.items(), key=lambda kv: kv[1]['spec']['ucb_c']):
    f=r['final']; s=f['regret']
    rows.append({'policy':name,'c':round(r['spec']['ucb_c'],4),'mean_regret':s['mean'],
                 '95%_low':s['low'],'95%_high':s['high'],'sd':s['sd'],
                 'median':f['regret_quantiles'][2],'q95':f['regret_quantiles'][4],
                 'best_arm_alloc':f['allocation']['mean'][-1],'late_optimal':f['late_optimal']['mean']})
display(pd.DataFrame(rows))
figure('ucb_c_sensitivity'); figure('ucb_c_comparison')
""")
md(r"""
**Interpretation:** Reducing $c$ from $\sqrt{2}$ to $0.05$ lowers mean pseudo-regret from $593.45$ to $29.34$ (best-arm share rises from $16.9\%$ to $95.4\%$; late optimal reaches $99.6\%$), even outperforming Thompson Sampling ($67.62$) on this fitted environment. However, $c\le 0.03$ induces heavy-tailed under-exploration lock-in (at $c=0.02$, median regret is $9.29$ yet mean is $116.98$ with SD $197.58$), and choosing $c<\sqrt{2}$ trades away Hoeffding's distribution-free $[0,1]$ guarantee for scale-specific tuning.

## 10. Limitations, references, and next steps

The original random/all file declaration is not encoded in a local CSV policy field. Historical intervals assume i.i.d. observations and do not account for the original selection, user dependence, or time changes. The simulator deliberately imposes stationarity and independence. All policy results are finite-budget results, with approximate pointwise intervals. Bootstrap conclusions are conditional on the selected items, and rare poor algorithm outcomes remain important.

We omit replay because filtering logs to eight items does not itself establish a uniformly randomized eight-arm logging scheme. No synthetic transformation, contextual model, or number-of-arms extension is needed for the current research questions. Final reports live in `report/` (NeurIPS 2026 format); the finalized six-page presentation deck lives in `presentation/`.

Sources: [OBD Hugging Face release](https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv); [OBD documentation](https://research.zozo.com/data.html); Sutton and Barto (2018), Chapter 2; [Lattimore and Szepesvari (2020)](https://tor-lattimore.com/downloads/book/book.pdf), Chapters 4, 5, 7; [Auer et al. (2002)](https://doi.org/10.1023/A:1013689704352); [Bubeck and Cesa-Bianchi (2012)](https://arxiv.org/abs/1204.5721); [Russo et al. (2018)](https://arxiv.org/abs/1707.02038).

See `docs/mathematics.md` and `docs/additional_experiment_results.md` for concise supporting material. Machine-readable results live in `results/data/`, and all displayed experiment plots derive from executed records.
""")
n=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':platform.python_version()}})
nbf.validate(n);nbf.write(n,ROOT/'notebooks/experiments.ipynb')
print('Built OBD notebook.')
