# Multi-Armed Bandits: Exploration, Exploitation, and Regret

A reproducible research-style project for **ESTR2018: Probability for Engineers**. Five algorithms and six controlled experiments connect Bernoulli estimation, Hoeffding confidence bounds, Beta posterior updating, and regret.

**Before submission:** fill in the team names and student IDs in the report and notebook. The original proposal and preliminary notebook at the repository root are preserved.

## Research story

We ask how uncertainty representations affect exploration over time, how reward gaps and extra alternatives change difficulty, and what concentration explains about confidence exploration.

The main experiment uses means (0.6, 0.5, 0.4, 0.3), 30,000 decisions, and 512 independent replications. Mean pseudo-regrets are **49.10 for Thompson Sampling**, **263.33 for UCB1**, and **480.44 for fixed epsilon 0.10**. Decreasing epsilon with c=10 yields 116.18 but much greater across-run variability. These are instance-specific findings, not universal rankings. Fixed epsilon beats UCB1 at 500 rounds, but the ranking reverses by 30,000. Small gaps impair identification without imposing monotone regret, because a wrong choice also becomes cheaper.

![Algorithm comparison](figures/final/main_regret.png)

## Deliverables

- [Guided, executed notebook](notebooks/experiments.ipynb)
- [Full research report](report/report.md)
- [Four-page academic report](report/report.pdf) and [LaTeX source](report/report.tex)
- [Six-slide editable presentation](presentation/bandits_presentation.pptx), [slide PDF](presentation/bandits_presentation.pdf), and [five-minute speaker script](presentation/script.md)
- [Processed experiment summaries](results/final/summary.csv) and [complete compact records](results/final/experiments.json)
- [Research design](docs/research_plan.md), [source provenance](docs/sources.md), and [verification record](docs/verification.md)

## Installation

Use Python 3.10 or later in a virtual environment. The recorded final experiments ran on Python 3.14.6. To reproduce the exact dependency versions, see [requirements-tested.txt](requirements-tested.txt); the flexible requirements below are more convenient on older Python installations. Random draws and last-bit numerical results can differ across versions.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

No external dataset, API, credentials, GPU, or network access is needed to run the installed project.

## Reproduce the experiments

Run these commands from the repository root:

```bash
python -m unittest discover -s tests -v
python experiments/run_experiments.py --profile quick
python experiments/make_figures.py --profile quick
python experiments/run_experiments.py --profile final
python experiments/make_figures.py --profile final
python experiments/verify_results.py
```

Quick mode uses 48 replications and short horizons; its output goes to `results/quick/` and `figures/quick/`, separately from final results. Final mode executes 52 policy/configuration combinations with 512 replications, plus 100,000 concentration trials at each fixed sample size. The saved run took approximately 55 seconds on the generation host; other machines may be slower. No full per-round reward arrays are saved.

The [JSON configuration](configs/experiments.json) stores horizons, replications, parameter grids, and master seed **20182760**. Seeds are SHA-256-derived from stable experiment/policy identifiers, so loop ordering does not change results. Separate generators govern reward and policy randomness. Algorithms use independent streams, not paired common random numbers. The horizon experiment reads prefixes of the main paths, whose checkpoints are correlated.

## Notebook

```bash
jupyter lab notebooks/experiments.ipynb
```

Run all cells in order. The default reads included final results and recomputes small validation examples. Set `RECOMPUTE=True` in the first code cell to rerun the chosen `PROFILE`. The notebook displays all core figures and numerical summaries with mathematical explanations. It has also been executed from a fresh Jupyter kernel. A command-line re-execution helper is available:

```bash
python experiments/execute_notebook.py
```

This helper uses `jupyter_client` and an installed `python3` kernel, both supplied by the notebook dependencies. If a custom environment needs a kernel, register it with `python -m ipykernel install --user --name python3`.

## Experiments and metrics

The main policies are Random, fixed epsilon 0.10, decreasing epsilon min(1,10K/t), canonical UCB1, and Beta(1,1) Thompson Sampling. All receive one observation per arm in random initial order, and empirical ties break uniformly. Only UCB1 requires this initialization; applying it consistently makes the protocol explicit.

1. **Main comparison:** regret, observed average reward, window-averaged optimal-action probability, and arm allocation.
2. **Gap:** symmetric two-arm means 0.5 +/- gap/2 for gaps 0.02, 0.05, 0.10, 0.20. Center and within-instance variance symmetry are controlled.
3. **Parameters:** fixed epsilon 0.01, 0.03, 0.10, 0.30 and decreasing coefficients 1,10,50.
4. **Horizon:** checkpoints from 100 to 30,000 rounds, reusing the main trajectories.
5. **Concentration:** fixed-size i.i.d. Bernoulli samples; empirical versus exact binomial tails and Hoeffding.
6. **Arms:** K=2,4,8,16, with one mean 0.6 and all others 0.5. Individual inferior gaps remain fixed.

Pseudo-regret sums differences in **true means**, not random realized rewards. It is random through action choices. Student-t intervals are pointwise approximate 95% Monte Carlo intervals for mean performance across independent replications. They are different from UCB confidence bonuses. Exact fixed-sample binomial tails provide a second check on the Hoeffding experiment; Wilson intervals handle zero Monte Carlo counts.

## Repository layout

```text
configs/                    Experiment settings
src/mab_project/            Environment, policies, metrics, simulator, figures
experiments/                Terminal runners, notebook authoring/execution, verification
tests/                      Analytic and deterministic correctness checks
notebooks/experiments.ipynb  Guided scientific notebook with executed outputs
results/final/              Compact checkpoint and final-run records; CSV summaries
figures/final/              PDF, SVG, and PNG scientific figures
report/                     Full Markdown report and four-page LaTeX/PDF report
presentation/               Editable slides, PDF, script, authoring source
docs/                       Research plan, provenance, verification
```

## Reports and slides

With TeX Live installed, rebuild the report using:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

The complete report is four A4 pages including references, with 11-point body text and one-inch margins. The full Markdown report and notebook retain all six investigations. Slides contain six pages and editable native charts. The script targets five minutes and should be rehearsed. The slide authoring source requires the Codex bundled `@oai/artifact-tool` runtime; editing the provided PPTX in PowerPoint or LibreOffice does not require that runtime. The compiled PDF is portable. Names and SIDs are intentionally not invented.

## Limitations and attribution

Results concern a finite set of independent stationary Bernoulli environments and a single Thompson prior. Finite curves do not prove asymptotic growth rates. The decreasing policy's rare poor runs create skewness, so mean intervals need caution. Parameter sweeps are exploratory, not held-out optimization. See the report for detailed limitations.

The project follows Sutton and Barto (2018), Lattimore and Szepesvari (2020), Auer et al. (2002), Bubeck and Cesa-Bianchi (2012), and Russo et al. (2018). Full references and links appear in [the report](report/report.md#references) and [BibTeX](report/references.bib). The repository records assistance with code, statistical exposition, and document preparation; the student authors should review the mathematics, rehearse the explanation, and comply with course disclosure rules before submission. No publisher figures or substantial copyrighted text are reproduced.
