"""Create the guided submission notebook; result files are produced separately."""
from pathlib import Path
import platform
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
n = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# Multi-Armed Bandits: Exploration, Exploitation, and Regret
**ESTR2018: Probability for Engineers**

This guided investigation combines reusable modules with executed Monte Carlo results. Fill in your team names and SIDs before submission.

**Research questions.** How does uncertainty guide exploration over different horizons? How do reward gaps and extra arms change difficulty? How do Hoeffding concentration and Beta posterior inference explain the results?

The original proposal-stage notebook remains at the repository root. This notebook corrects its optimal-action metric labeling and adds independent random streams, uncertainty intervals, tests, five policies, and controlled experiments.

**Run all cells from a fresh Python kernel.** The default reads the included final results (512 replications per bandit configuration) and runs a small reproducibility check. Set `RECOMPUTE=True` to rerun the selected profile and regenerate figures. `PROFILE='quick'` is for development; use `'final'` to reproduce the report. The full main experiment uses 30,000 rounds and the supplementary studies use 15,000. Timing depends on hardware.
""")
code("""
import json
import sys
from pathlib import Path
import numpy as np
from IPython.display import display, Image, HTML, Markdown

ROOT = Path.cwd()
if not (ROOT / 'src' / 'mab_project').is_dir():
    ROOT = ROOT.parent
assert (ROOT / 'src' / 'mab_project').is_dir(), 'Start Jupyter from this repository or its notebooks folder.'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from mab_project.algorithms import PolicySpec, MAIN_POLICIES
from mab_project.simulation import simulate
from mab_project.visualization import make_figures
from run_experiments import run

PROFILE = 'final'
RECOMPUTE = False
if RECOMPUTE:
    data = run(PROFILE)
    make_figures(data, ROOT / 'figures' / PROFILE)
else:
    data = json.loads((ROOT / 'results' / PROFILE / 'experiments.json').read_text())
print('Profile:', PROFILE)
print('Replications:', data['metadata']['config']['profiles'][PROFILE]['replications'])
print('Master seed:', data['metadata']['config']['seed'])
print('Recorded simulation seconds:', round(data['metadata']['elapsed_seconds'], 2))

def show_figure(stem):
    display(Image(filename=str(ROOT / 'figures' / PROFILE / (stem + '.png'))))

def table(headers, rows):
    from html import escape
    content = '<table><thead><tr>' + ''.join('<th>' + escape(str(x)) + '</th>' for x in headers) + '</tr></thead><tbody>'
    for row in rows:
        content += '<tr>' + ''.join('<td>' + escape(str(x)) + '</td>' for x in row) + '</tr>'
    display(HTML(content + '</tbody></table>'))
""")
md(r"""
## 1. Model, conditional expectation, and regret

Each arm has an i.i.d. reward stack $X_{i,s}\sim\mathrm{Bernoulli}(\mu_i)$ independent of all other stacks. Means remain fixed. The policy sees only chosen-arm outcomes. The environment uses hidden means for reward generation; evaluation uses them for regret.

$$\mu^*=\max_i\mu_i,\quad\Delta_i=\mu^*-\mu_i,\quad N_i(T)=\sum_{t=1}^T\mathbf1\{A_t=i\}.$$

Observed reward $Y_t$ is binary, whereas $E[Y_t\mid\mathcal H_{t-1},A_t]=\mu_{A_t}$ is an expectation. Total expectation gives $E[Y_t]=\sum_i\mu_iP(A_t=i)$.

$$R_T=\sum_t(\mu^*-\mu_{A_t})=\sum_i\Delta_iN_i(T),\qquad E[R_T]=\sum_i\Delta_iE[N_i(T)].$$

This cumulative **pseudo-regret** is random through adaptive choices and nonnegative. Realization-based loss $T\mu^*-\sum_tY_t$ also includes reward noise and may be negative. It has the same expectation but is a different random variable. Our simulator checks the regret/count identity in each batch.
""")
code("""
# A fresh computation: equal means imply zero pseudo-regret for every policy.
for spec in MAIN_POLICIES:
    small = simulate([0.5, 0.5], spec, horizon=100, replications=16, seed=42)
    assert small['final']['regret']['mean'] == 0
a = simulate([0.7, 0.3], PolicySpec('UCB1', 'ucb1'), 200, 32, 123)
b = simulate([0.7, 0.3], PolicySpec('UCB1', 'ucb1'), 200, 32, 123)
assert a == b
print('Fresh equal-mean and deterministic-seed checks passed.')
""")
md(r"""
## 2. Algorithms and two notions of uncertainty

All policies sample each arm once in random order. Random selection then chooses uniformly. Fixed epsilon-greedy explores uniformly among **all** arms with probability epsilon. Decreasing epsilon uses $\epsilon_t=\min(1,cK/t)$, default $c=10$.

UCB1 selects the largest $\widehat\mu_{i,N_i(t-1)}+\sqrt{2\ln(t)/N_i(t-1)}$. For fixed n, one-sided Hoeffding gives failure at most $e^{-2nr^2}$; setting this to $t^{-4}$ recovers the canonical radius. A fixed-n statement cannot be substituted conditionally at a random adaptive count without additional argument. Union bounds over reward-stack sample sizes and time provide that argument.

Thompson Sampling uses independent Beta(1,1) priors. A success increments alpha, a failure increments beta:

$$\mu_i\mid\mathcal H_t\sim\mathrm{Beta}(\alpha_i+s_i,\beta_i+f_i).$$

It draws a plausible **probability** from each posterior and chooses the largest. These are posterior beliefs, while UCB indices are frequentist confidence constructions. Neither is the Monte Carlo interval around a plot of mean performance.

For M independent runs, the plots use pointwise approximate 95% intervals $\bar Z\pm t_{M-1,.975}s/\sqrt M$. Independence holds across runs. Within a trajectory the observations and checkpoints are dependent. The intervals are not simultaneous, and skewed regret can affect approximate coverage. We do not infer statistical significance from interval overlap.
""")
md(r"""
## 3. Main algorithm comparison

Means are (0.6, 0.5, 0.4, 0.3). The seed scheme gives each experiment/policy independent streams, with separate reward and policy generators. There is no paired common-random-number comparison. All algorithms learn online and receive no true means.

The figures report cumulative pseudo-regret, observed average reward, window-averaged probability of optimal action, and arm-allocation frequencies. The windowed probability differs from the cumulative fraction of optimal choices, which we retain as a separate metric.
""")
code("""
rows = []
for name, r in data['main'].items():
    f = r['final']; s = f['regret']
    rows.append([name, f\"{s['mean']:.2f} [{s['low']:.2f}, {s['high']:.2f}]\",
                 f\"{s['sd']:.2f}\", f\"{f['reward']['mean']:.5f}\", f\"{f['late_optimal']['mean']:.4f}\"])
table(['Policy', 'Pseudo-regret [95% MC interval]', 'Across-run SD', 'Observed reward', 'Optimal fraction (last 10%)'], rows)
show_figure('main_regret')
show_figure('learning_metrics')
show_figure('arm_allocation')
""")
md("""
**Interpretation.** In the final results, Thompson Sampling has the lowest main-instance mean regret. UCB1's conservative radius encourages more exploration. Decreasing epsilon has a small median but a much larger standard deviation, reflecting occasional poor learning. The accompanying Markdown report gives exact numerical comparisons. The random baseline has expected regret T times the mean gap; fixed epsilon has a continuing exploration cost even after learning.
""")
code("""
r = data['main']['Random']
means = np.array(r['means']); expected = r['horizon'] * (means.max() - means).mean()
print('Random analytic expected regret:', expected)
print('Random Monte Carlo mean:', r['final']['regret']['mean'])
r = data['main']['Decreasing epsilon (c=10)']
print('Decreasing-epsilon regret quantiles (5%, 50%, 95%):', r['final']['regret_quantiles'])
print('Maximum observed regret:', max(r['replicate_final']['regret']))
""")
md(r"""
## 4. Reward-gap sensitivity

Two-arm means are $(0.5+\Delta/2,0.5-\Delta/2)$, with the same center and equal within-instance variances. Their common variance changes slightly with delta. Larger gaps should improve identification because concentration resolves a fixed separation more quickly. But pseudo-regret is $\Delta N_{\mathrm{sub}}(T)$: errors become cheaper as delta shrinks. It is essential to inspect both regret and the optimal-action probability.
""")
code("""
show_figure('gap_sensitivity')
rows = []
for gap, rs in data['gap'].items():
    for name in ['UCB1', 'Thompson Sampling']:
        f = rs[name]['final']
        rows.append([gap, name, f\"{f['regret']['mean']:.2f}\", f\"{f['late_optimal']['mean']:.4f}\"])
table(['Gap', 'Policy', 'Mean regret', 'Late optimal fraction'], rows)
""")
md("""
**Interpretation.** Smaller gaps reduce late identification accuracy. UCB1's regret is nonmonotone over this gap grid because the error rate and the cost per error move in opposite directions. This finding does not contradict the gap-dependent upper bound, which is not an equality for finite horizons.
""")
md(r"""
## 5. Exploration sensitivity

We vary fixed epsilon over 0.01, 0.03, 0.10, 0.30, and decreasing coefficient c over 1, 10, 50. Small exploration budgets can prolong erroneous early rankings. Large budgets spend reward on arms that are already well understood. A $1/t$ schedule alone does not guarantee logarithmic expected regret for arbitrary constants and gaps. These are sensitivity comparisons on a single instance, not independent training/validation tuning.
""")
code("""
show_figure('parameter_sensitivity')
table(['Setting', 'Mean regret', 'Across-run SD'], [[name, f\"{r['final']['regret']['mean']:.2f}\", f\"{r['final']['regret']['sd']:.2f}\"] for name, r in data['sensitivity'].items()])
""")
md(r"""
## 6. Time horizon

We use the same main trajectories at several checkpoints. All policies are horizon-independent; no decision uses a future horizon. Outcomes at different horizons are correlated. For fixed positive gaps UCB1 has a logarithmic expected-regret upper bound. Fixed epsilon incurs linear exploration loss if some arm is suboptimal. Plotting $R_T/T$ and $R_T/\log T$ helps interpret curves but does not prove either asymptotic statement.
""")
code("""
show_figure('horizon_sensitivity')
rows = []
for t in data['horizons']:
    row = [t]
    for name in data['main']:
        r = data['main'][name]
        row.append(f\"{r['curves']['regret']['mean'][r['rounds'].index(t)]:.2f}\")
    rows.append(row)
table(['T'] + list(data['main']), rows)
""")
md("""
**Interpretation.** In the final run, fixed epsilon has lower mean regret than UCB1 at 500 rounds, but UCB1 performs better by 30,000. Short-horizon performance and asymptotic growth answer different questions.
""")
md(r"""
## 7. Direct Hoeffding concentration experiment

For fixed $\mu=0.5$ and sample size n, generate 100,000 independent binomial counts. Each count has exactly the distribution of the sum of n i.i.d. Bernoulli observations. We measure $P(|\hat\mu_n-\mu|\geq0.1)$, compare with an exact binomial sum and $\min(1,2e^{-2n(0.1)^2})$, and use Wilson intervals for Monte Carlo proportions. These are fixed-n samples, not adaptively collected bandit data.

For a single confidence level valid over all arms and sample sizes, an illustrative union-bound radius is $\sqrt{\ln(\pi^2Kn^2/(3\delta))/(2n)}$. Summing $6\delta/(\pi^2Kn^2)$ over arms and n gives delta. This differs from canonical UCB1 and clarifies the extra work needed for adaptive sampling guarantees.
""")
code("""
show_figure('hoeffding_concentration')
table(['n', 'Deviation count', 'MC probability', 'Exact binomial', 'Hoeffding bound', 'Wilson upper'],
      [[r['n'], r['deviations'], f\"{r['empirical']:.6g}\", f\"{r['exact']:.6g}\", f\"{r['hoeffding']:.6g}\", f\"{r['high']:.6g}\"] for r in data['concentration']])
""")
md("""
**Interpretation.** The exact and empirical tails decline as n grows, and Hoeffding provides a conservative upper bound. Zero observed events at n=500 is compatible with a nonzero exact event probability. The experiment checks the fixed-sample statement, not a conditional confidence claim at a random bandit sample size.
""")
md(r"""
## 8. More arms with controlled gaps

For K=2,4,8,16, use means (0.6,0.5,...,0.5). Every inferior arm has gap 0.1. The policy is not told that their means match. Additional arms therefore add unknown alternatives without changing individual gap difficulty. The decreasing schedule cK/t deliberately gives a larger exploration budget when K increases.
""")
code("""
show_figure('number_of_arms')
table(['K', 'Policy', 'Mean regret', 'Late optimal fraction'],
      [[k, name, f\"{r['final']['regret']['mean']:.2f}\", f\"{r['final']['late_optimal']['mean']:.4f}\"]
       for k, rs in data['arms'].items() for name, r in rs.items()])
""")
md("""
**Interpretation.** Adding inferior alternatives increases regret in the tested families. The decreasing schedule has lower mean regret than Thompson Sampling at K=16 in the final results. This rules out a universal empirical ranking even within our controlled collection.

## 9. Conclusions and limits

Concentration explains why close arm means take more evidence to distinguish. Posterior sampling uses a different representation of uncertainty and performs strongly on the main instance. Probability of choosing the best arm, cumulative loss, and variability across runs should be reported together.

Our intervals are approximate and pointwise, not simultaneous guarantees. Rare decreasing-exploration failures can remain imprecisely measured. We study stationary independent Bernoulli models and a single Beta prior. We do not infer real-world applicability, universal dominance, or asymptotic proof from finite experiments. See `report/report.md` for complete discussion and `results/final/summary.csv` for processed summaries.

## References and implementation

- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, Chapter 2.
- Lattimore and Szepesvari (2020), *Bandit Algorithms*, Chapters 4, 5, 7. https://tor-lattimore.com/downloads/book/book.pdf
- Auer, Cesa-Bianchi, Fischer (2002), *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning 47, 235-256. https://doi.org/10.1023/A:1013689704352
- Bubeck and Cesa-Bianchi (2012), *Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems*. https://arxiv.org/abs/1204.5721
- Russo et al. (2018), *A Tutorial on Thompson Sampling*. https://arxiv.org/abs/1707.02038

The code, saved seeds, configuration, figures, and tests form part of this notebook's reproducibility record. No external dataset is needed.
""")
n.cells = cells
n.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": platform.python_version()}}
(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(n, ROOT / "notebooks/experiments.ipynb")
print("Built guided notebook.")
