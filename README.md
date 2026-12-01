# Multi-Armed Bandits: Exploration, Exploitation, and Regret

**ESTR2018: Probability for Engineers, The Chinese University of Hong Kong.**

We investigate exploration, probability estimation, confidence bounds, posterior updating, and pseudo-regret in a **real-data-calibrated stationary Bernoulli simulation**. This stage delivers implemented experiments, a guided notebook, and the selected six-page LaTeX presentation for **December 2, 2026**, designed for a 4.5-minute talk budget. Final reports and report-specific layouts are deferred.

## Dataset and environment

`data/all.csv` is the user-provided Open Bandit Dataset file, declared campaign `all` / logging policy `random`. The preserved [selection notebook](data/scripts.ipynb) explicitly chooses raw **position 2**, although position 1 has the highest overall CTR. We retain that choice.

Fixed item IDs: **[71,74,16,76,53,37,47,60]**. Preprocessing reproduces **45,505 impressions and 176 clicks** across these items. Item 60 has fitted CTR 58/5666, approximately **1.02365%**, and a runner-up gap of approximately **0.00474294 probability units** (0.474294 percentage points). [selected_arms.csv](data/processed/selected_arms.csv) contains exact counts, CTRs, Wilson intervals, gaps, and ranks. [environment.json](data/processed/environment.json) is the single source of experimental probabilities and provenance.

![Historical CTRs](results/figures/dataset/ctr_wilson.png)

Every simulated pull generates fresh Bernoulli(fitted CTR) feedback. This equals independent sampling **with replacement** from binary historical outcomes; horizons are not limited by historical impressions. It is not historical replay, deployment, or an off-policy-value estimate. No context or propensity weighting enters the fitted reward model. The CSV has no policy/campaign column: uniform 0.0125 propensities and reference count matches corroborate, but do not prove, its declared origin. See [sources](docs/sources.md) and [OBD documentation](https://research.zozo.com/data.html). Raw data remain preserved locally and are ignored by Git for size.

## Install and reproduce

Use Python >=3.10. Actual execution versions are in [requirements-tested.txt](requirements-tested.txt). Different library versions can change exact random draws.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python data/preprocessing/preprocess_obd.py --input data/all.csv --output data/processed
python -m unittest discover -s tests -v
python experiments/run_experiments.py --profile quick
python experiments/make_figures.py --profile quick
python experiments/run_experiments.py --profile full
python experiments/make_figures.py --profile full
python experiments/verify_results.py --profile full --replay
```

Preprocessing loads only item, position, click, timestamp, and propensity columns in chunks. It exports position/item/selected daily summaries, reconstructs the notebook's thresholds and quantile selection, validates fixed IDs and checkpoint counts, and hashes the raw input. It raises an error on a mismatch instead of silently changing arms. Input/output paths, `--selection`, and `--chunksize` are configurable.

[selection.json](configs/selection.json) fixes the selection; [experiments.json](configs/experiments.json) sets budgets and master seed **20182760**. SHA-256-derived seeds are stable by experiment/policy name. Reward and policy generators are separate; algorithms use independent streams, not a paired design. Time checkpoints within each trajectory are correlated.

Quick mode: 24 runs, 3,000 decisions. The separately labeled E1 pilot: 64 runs, 300,000 decisions. Full E1-E3: **500 independent runs, 100,000 decisions**. Nested E4: 20 outer vectors, 50 inner runs/vector/policy, 50,000 decisions. Commands for individual studies:

```bash
python experiments/run_experiments.py --profile full --experiments E1 E2
python experiments/gap_sensitivity.py --profile full
python experiments/uncertainty_analysis.py --profile full
```

## Research questions and executed experiments

- **RQ1 / E1:** Random, fixed epsilon 0.10, canonical UCB1, and Beta(1,1) Thompson Sampling. Decreasing epsilon c=100 is secondary. Track regret, observed reward, optimal choices, allocations, and horizon checkpoints.
- **RQ2 / E2:** epsilon={0,0.01,0.03,0.10,0.20}; secondary min(1,cK/t) for c={10,100,1000}. This is fixed-environment sensitivity, not general hyperparameter optimization.
- **RQ3 / E3:** actual item pairs [60,47], [60,37], [60,71], with unmodified empirical CTRs. Smaller gaps affect both error rates and error costs; changing competitors also changes variance.
- **RQ3 / E4:** Wilson CTR intervals, relative standard errors, a 20,000-draw binary bootstrap diagnostic, and an explicit nested bootstrap/policy comparison. Conditional inner Monte Carlo uncertainty is kept separate from outer historical resampling. This does not correct original arm selection.

Full E1-E4 have executed. [Research plan](docs/research_plan.md) explains pilot/scope decisions; [probability notes](docs/mathematics.md) give the mathematical foundations. No synthetic experimental instances, replay, contextual models, or number-of-arms study are included.

![Main experiment](results/figures/full/main_regret.png)

E1 mean pseudo-regret at 100,000 decisions: **634.98 Random**, **123.65 fixed epsilon 0.10**, **593.12 UCB1**, **67.62 Thompson Sampling**. Secondary decreasing c=100 gives **75.62**, with much greater variability. These are conditional-on-fitted-vector findings. UCB1 bonuses remain large relative to these CTR gaps; greedy or rapidly decreasing exploration can preserve wrong early rankings. There is no universal ranking or asymptotic proof from these curves.

## Metrics and outputs

Pseudo-regret sums differences in fitted probabilities, not realized reward noise. Its time-sum/count identity is checked. Cumulative optimal fraction, disjoint-window optimal probability, and optimal fraction in the final 10% are distinct metrics. All policies initially sample each arm once in random order, an explicit experimental convention; empirical ties break uniformly.

Intervals are pointwise approximate 95% Student-t intervals for mean performance across independent simulations, not simultaneous bands, historical CTR uncertainty, or UCB's internal bounds. Quantiles/standard deviations describe skewed results. E4 uses outer environments as outer uncertainty units, with conditional inner standard errors retained separately.

- `data/processed/`: descriptive CSVs and environment metadata.
- `src/mab_project/`: reusable preprocessing, environment, policies, metrics, statistics, simulation, plotting.
- `experiments/`: configurable terminal runners and artifact helpers.
- `results/data/{quick,pilot,full}/`: E1-E4 JSONs, E1-E3 final CSV summaries, E4 bootstrap CSV.
- `results/figures/dataset/` and `results/figures/full/`: shared experimental PDF/PNG/SVG figures.
- `notebooks/experiments.ipynb`: guided, reproducible notebook with the same modules/results.
- `proposal/`: original proposal source and submitted PDF, with LaTeX scratch files in `build/`.
- `presentation/`: selected six-page deck, speaker notes, and script; source sections in `tex/`, figures in `figures/`, and LaTeX scratch files in `build/`.

## Notebook and preliminary talk

```bash
jupyter lab notebooks/experiments.ipynb
python experiments/execute_notebook.py
python experiments/prepare_presentation.py --profile full
latexmk -cd -pdf -outdir=build -interaction=nonstopmode -halt-on-error presentation/main.tex
mv presentation/build/main.pdf presentation/main.pdf
```

The notebook loads saved full outputs and computes small fresh checks by default; set `RECOMPUTE=True` to rerun. The helper executes a fresh `python3` Jupyter kernel. The [original proposal PDF](proposal/proposal.pdf) and [proposal source](proposal/proposal.tex) are kept together. The [course template](docs/resources/presentation_template.tex) remains available as a reference.

The [six-page presentation](presentation/main.pdf) and [LaTeX entry point](presentation/main.tex) use the saved E1/E2 results. The template's 16:9 layout, 12pt base type, navy/teal colors, margins, and footer are retained. The asset-preparation command accepts only `full` and writes generated tables and settings into `presentation/tex/`. Fill in the team-name placeholders in `presentation/tex/style.tex` when editing the slides is authorized.

The revised December 1 preparation provides the [complete 4:50 oral script](presentation/script.md), [annotated speaker notes](presentation/speaker_notes.md), [slide-by-slide instructions](presentation/presentation_instructions.md), [concurrent partner blackboard plan](presentation/blackboard_plan.md), and [mathematical Q&A](presentation/mathematical_qa.md). Presenter A covers pages 1–4 and B covers pages 5–6. The non-speaking partner writes while the explanation continues; handwriting is not an added silent block. The talk follows the displayed 500-run, 100,000-round results. No experiment is rerun. [Scientific verification](docs/presentation_verification.md) records the checks. Older [additional results](docs/additional_experiment_results.md) remain separate report material, outside the main speech. The finalized PDF, LaTeX, figures, code, and saved results remain unchanged.

`experiments/verify_presentations.py` remains unchanged and has an old short-talk timing threshold. Both current script files again contain matching complete spoken passages, but that helper does not validate the requested 4:50 two-presenter schedule. Use the scientific verification record and rehearse both partners together. Updating the Python timing rule is deferred under the Markdown-only restriction.

## Limitations and cleanup

Historical CTRs have only 5-58 observed clicks per arm. Marginal Wilson intervals assume independent binary data and do not account for temporal/user dependence or selection using all observations. Stationarity is a simulation assumption. Bootstrap sensitivity conditions on the fixed eight arms. Read [verification](docs/verification.md) for checks and scope.

Obsolete synthetic modules, experiments, notebooks, figures, results, reports, and archives were moved recoverably into `.archive/2026-11-15-legacy/`; see [audit](docs/audit.md). Original data, selection notebook, proposal, and template were preserved. Existing user Git changes were not reset. No final assessment report or full Markdown report is generated in this stage. Replay and arm-count extensions are intentionally omitted.
