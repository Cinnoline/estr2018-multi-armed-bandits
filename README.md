# Multi-Armed Bandits: Exploration, Exploitation, and Regret

**ESTR2018: Probability for Engineers — Course Project, The Chinese University of Hong Kong.**

We investigate exploration, probability estimation, confidence bounds, Bayesian posterior updating, and cumulative pseudo-regret in a **real-data-calibrated stationary Bernoulli bandit** using empirical click-through rates (CTRs) from the Open Bandit Dataset (OBD). The repository contains the complete simulation package, reproducible experiment runners (**E1–E5** plus **E1-long**), unit tests, saved full-budget results and figures, a guided Jupyter notebook, the finalized six-page presentation deck, and the NeurIPS 2026 LaTeX project report.

## Dataset and Environment

- **Raw data source:** Open Bandit Dataset (`random/all/all.csv`; 1,374,327 impressions, Nov 24–30, 2019; 80 items `0–79`, uniform propensity `0.0125`), downloaded from Hugging Face at https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv (see also [OBD documentation](https://research.zozo.com/data.html)). The large raw file `data/all.csv` is kept locally and gitignored.
- **Arm selection:** Retaining raw recommendation **position 2** (`458,158` impressions, `1,590` clicks; preserved from [data/scripts.ipynb](data/scripts.ipynb)) and selecting eight distinct items nearest evenly spaced empirical-CTR quantiles yields fixed item IDs **`[71, 74, 16, 76, 53, 37, 47, 60]`** totaling **45,505 impressions and 176 clicks**.
- **Calibrated reward model:** Item 60 is the best fitted arm (`58 / 5,666 ≈ 1.02365%`) with top gap $\Delta_{\min} = 0.47429$ percentage points (`0.00474294` probability units) over Item 47 (`0.54936%`). Exact counts, Wilson 95% intervals, gaps, and provenance live in [selected_arms.csv](data/processed/selected_arms.csv) and [environment.json](data/processed/environment.json).
- **Simulation semantics:** Each simulated pull draws fresh $\mathrm{Bernoulli}(\widehat{p}_i)$ feedback (equivalent to independent sampling *with replacement* from historical binary clicks). This is a stationary data-calibrated simulation, not offline historical replay or deployment.

![Historical CTRs](results/figures/dataset/ctr_wilson.png)

## Experimental Structure

All experiments share the validated eight-arm OBD environment, master seed `20182760`, deterministic SHA-256 per-policy seeds, separated policy/reward RNG streams, and randomized one-pull-per-arm initialization with uniform tie-breaking.

| Exp. | Research Focus | Environment ($K$) | Policies / Swept Parameters | Budget ($M \times T$) | Runner |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | Core strategy comparison (RQ1) | 8 OBD arms | Random, fixed $\epsilon=0.10$, decreasing $\epsilon_t=\min(1, c_{\mathrm{d}}K/t)$ ($c_{\mathrm{d}}=100$), canonical UCB1 ($c=\sqrt{2}$), $\mathrm{Beta}(1,1)$ Thompson Sampling | $500 \times 100\text{k}$ | [main_comparison.py](experiments/main_comparison.py) |
| **E1-long** | Long-horizon extension of E1 (RQ1) | 8 OBD arms | Canonical UCB1, fixed $\epsilon=0.10$, Thompson Sampling, $c$-UCB ($c=0.05$) | $64 \times 1\text{M}$ | [long_horizon.py](experiments/long_horizon.py) |
| **E2** | Exploration intensity (RQ2) | 8 OBD arms | Fixed $\epsilon \in \{0, 0.01, 0.03, 0.10, 0.20\}$; decreasing $c_{\mathrm{d}} \in \{10, 100, 1000\}$ | $500 \times 100\text{k}$ | [epsilon_sensitivity.py](experiments/epsilon_sensitivity.py) |
| **E3** | Two-arm reward-gap sensitivity (RQ2) | 3 OBD pairs ($K=2$) | Tuples `(60, 47)`, `(60, 37)`, `(60, 71)`; E1 core + $c$-UCB ($c \in \{0.05, 0.10\}$) | $500 \times 100\text{k}$ | [gap_sensitivity.py](experiments/gap_sensitivity.py) |
| **E4** | Historical CTR uncertainty (RQ3) | 8 OBD arms | 20,000-draw binomial CTR bootstrap; nested comparison of $\epsilon=0.10$, UCB1, TS, $c$-UCB ($c \in \{0.05, 0.10\}$) | $20 \times 50 \times 50\text{k}$ | [uncertainty_analysis.py](experiments/uncertainty_analysis.py) |
| **E5** | Parameterized $c$-UCB study (RQ1–RQ2) | 8 OBD arms | $c$-UCB with $c \in \{0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.50, 1.00, \sqrt{2}\}$ vs. E1 | $500 \times 100\text{k}$ | [ucb_sensitivity.py](experiments/ucb_sensitivity.py) |

## Key Findings

- **E1 (Core comparison, $T=100\text{k}$, $M=500$):** Mean cumulative pseudo-regret is **634.98** (Random), **593.12** (canonical UCB1, only 16.94% Arm-60 pulls), **123.65** (fixed $\epsilon=0.10$), **75.62** (decreasing $c_{\mathrm{d}}=100$, heavy lock-in tail with SD `125.48`), and **67.62** ($\mathrm{Beta}(1,1)$ Thompson Sampling, SD `12.62`, 89.76% Arm-60 share). Canonical UCB1 over-explores because its worst-case $[0,1]$ Hoeffding bonus ($c=\sqrt{2}$, variance proxy $1/4$) creates relative bonus differences that cancel the `0.474 pp` CTR gap.
- **E5 ($c$-UCB sweep, $T=100\text{k}$, $M=500$):** Rescaling the bonus to $c\sqrt{\ln(t)/N_i(t-1)}$ produces a sharp U-curve. Lowering $c$ from $\sqrt{2}$ (`593.45`) to `0.10` (`86.00`) and `0.05` (**`29.34`**, SD `18.96`, 95.42% Arm-60 share, 99.56% late optimal) cuts regret by 20 times, while $c \le 0.03$ induces heavy-tailed bimodal lock-in (`c=0.02`: median `9.29`, mean `116.98`, SD `197.58`).
- **E1-long (Extension of E1 to $T=1\text{M}$, $M=64$):** Canonical UCB1 learns gradually ($R_T/T$: `0.00594 -> 0.00488`; Arm-60 share `16.87% -> 29.78%`, late `40.17%`, regret `4,880.03`), fixed $\epsilon=0.10$ grows linearly (`718.66`, late optimal hitting its `91.25%` ceiling), while Thompson Sampling (`96.89`, late `99.80%`) and $c$-UCB `0.05` (`34.03`, late `99.94%`) flatten logarithmically.
- **E3 & E4 (Gap & bootstrap robustness):** In E3, wider gaps raise canonical UCB1 regret (`186.37 -> 285.05`) despite fewer errors (`39.3k -> 30.3k`) via $R_T = \Delta N_{\mathrm{sub}}$, whereas Thompson (`13.56 -> 7.56`) and $c$-UCB (`c=0.05`: `7.52 -> 2.86`; `c=0.10`: `15.89 -> 9.92`) reduce both monotonically. In E4, Item 60 wins `99.815%` of 20,000 bootstrapped historical CTR draws, and across 20 nested outer worlds ($T=50\text{k}$), outer-world mean regret is `28.54` ($c$-UCB `0.05`), `60.53` (Thompson, lowest outer SD `4.04`), `72.48` ($c$-UCB `0.10`), `76.64` ($\epsilon=0.10$), and `296.00` (UCB1).

![c-UCB Sensitivity and Main Comparison](results/figures/full/ucb_c_sensitivity.png)

![E1-long Million-Round Cohort](results/figures/full/long_horizon.png)

## Install and Reproduce

Use Python `>= 3.10` (exact tested package versions are listed in [requirements-tested.txt](requirements-tested.txt)).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e .

# 1. Preprocess raw OBD CSV (place Hugging Face random/all/all.csv at data/all.csv)
python3 data/preprocessing/preprocess_obd.py --input data/all.csv --output data/processed

# 2. Run unit tests (20 tests; requires no raw CSV)
python3 -m unittest discover -s tests -v

# 3. Run quick smoke test or full experiments (E1, E1_long, E2, E3, E4, E5)
python3 experiments/run_experiments.py --profile quick
python3 experiments/run_experiments.py --profile full

# 4. Regenerate all dataset, experiment, and NeurIPS report figures
python3 experiments/make_figures.py --profile full

# 5. Verify all 44 full configurations, nested bootstrap, and exact replays
python3 experiments/verify_results.py --profile full --replay

# 6. Rebuild and execute the guided notebook from a fresh kernel
python3 experiments/build_notebook.py
python3 experiments/execute_notebook.py
```

Run individual studies with `--experiments`, e.g.:

```bash
python3 experiments/run_experiments.py --profile full --experiments E1 E5 E1_long
python3 experiments/run_experiments.py --profile full --experiments E3 E4
```

### Compiling the Report (NeurIPS 2026 Format)

The report follows the ESTR2018 guideline (10pt Times main text, strictly 6 pages for main text, followed by References and a brief numerical Appendix) in two synced copies sharing [report/report_body.tex](report/report_body.tex):
- [report/report.pdf](report/report.pdf) — clean Gradescope submission copy without a repository link.
- [report/report_with_repo.pdf](report/report_with_repo.pdf) — copy linking to this GitHub repository.

```bash
latexmk -cd -pdf -outdir=build -interaction=nonstopmode -halt-on-error report/report.tex
latexmk -cd -pdf -outdir=build -interaction=nonstopmode -halt-on-error report/report_with_repo.tex
cp report/build/report.pdf report/report.pdf
cp report/build/report_with_repo.pdf report/report_with_repo.pdf
```

## Repository Layout

- `configs/`: [selection.json](configs/selection.json) (fixed arm-selection config) and [experiments.json](configs/experiments.json) (budgets, sweeps, master seed).
- `data/`: [preprocess_obd.py](data/preprocessing/preprocess_obd.py), exploratory [scripts.ipynb](data/scripts.ipynb), and `data/processed/` summaries (`environment.json`, `selected_arms.csv`, `position_statistics.csv`, `item_statistics.csv`, `selected_daily.csv`).
- `src/mab_project/`: core package (`environment.py`, `algorithms.py`, `metrics.py`, `statistics.py`, `simulation.py`, `preprocessing.py`, `plotting.py`).
- `experiments/`: terminal runners (`run_experiments.py`, `main_comparison.py`, `long_horizon.py`, `epsilon_sensitivity.py`, `gap_sensitivity.py`, `uncertainty_analysis.py`, `ucb_sensitivity.py`), figure generator (`make_figures.py`), verifier (`verify_results.py`), and notebook builders (`build_notebook.py`, `execute_notebook.py`).
- `tests/`: [test_correctness.py](tests/test_correctness.py) (20 unit tests covering algorithms, $c$-UCB validation, regret identity, snapshots, intervals, and preprocessing).
- `results/`: saved full JSON/CSV outputs (`results/data/full/E1`–`E5` + `E1_long`) and figures (`results/figures/dataset/`, `results/figures/full/`).
- `notebooks/`: executed guided walkthrough [experiments.ipynb](notebooks/experiments.ipynb).
- `report/`: NeurIPS 2026 report sources (`report_body.tex`, `report.tex`, `report_with_repo.tex`, `neurips_2026.sty`, `references.bib`), vector figures (`report/figures/*.pdf`), and compiled PDFs.
- `presentation/`: finalized six-page Beamer slide deck ([main.pdf](presentation/main.pdf), [main.tex](presentation/main.tex), `tex/`, `figures/`).
- `proposal/`: original project proposal ([proposal.pdf](proposal/proposal.pdf), [proposal.tex](proposal/proposal.tex)).
- `docs/`: [mathematics.md](docs/mathematics.md) (probability & algorithm notes) and [additional_experiment_results.md](docs/additional_experiment_results.md) (`E1-long` and endpoint UCB1 diagnostic tables).
