# Repository audit and preservation (15 November 2026)

The active project previously contained generated synthetic experiments with means near 0.3-0.6, a final report, report-specific figures, obsolete six-slide source, result JSONs, and a ZIP distribution. These do not describe the requested OBD-calibrated project. The existing Git worktree already had deleted root demonstration/chart temporaries and deleted old PPTX/PDF files; these unrelated user changes were not restored. The old report PDF also had a local modification, so it was preserved in the archive rather than discarded.

## Recoverable removal from the active project

The following known generated targets were moved to `.archive/2026-11-15-legacy/`, preserving their relative paths: `src/mab_project/`, `experiments/`, `tests/`, `presentation/`, `report/`, `output/`, `notebooks/experiments.ipynb`, `figures/final/`, `figures/quick/`, `results/final/`, `results/quick/`, `configs/experiments.json`, and the old `docs/research_plan.md`, `docs/sources.md`, `docs/verification.md`. The previous README was copied there before replacement. Nothing in raw data was deleted. The archive is ignored by Git and is not an active dependency. These generated files remain recoverable there and tracked originals also remain in Git history. No new final report is generated in this rebuild.

## Preserved inputs

- `data/all.csv`: raw, 695501426 bytes; SHA-256 `f24fdf91e38de41dcd15f2482279358766556be04155b35882e327b465d104b7`.
- `data/scripts.ipynb`: the user's analysis and selected-arm procedure, unchanged; SHA-256 `257863279ecd194c93b8f7f0320b4e5d8ae055905a22bd66289f34a14ac94612`.
- `proposal.tex` and `proposal.pdf`: original proposal, unchanged. PDF SHA-256 `2601a16ad31ca941a3b1654cac043812734591754c0de9e2fa6a894d0863f756`.
- Root `presentation.tex`: supplied five-frame 16:9, 12pt Beamer template. An exact original copy is preserved at `docs/resources/presentation_template.tex`, SHA-256 `8357c22c35b5bc96c8e4813dae76cd1c8ddcd317720241e9fb2c3108fc8b1543`. The populated source is moved into `presentation/presentation.tex` and retains its colors, margins, fonts, footer, frame structure, and date.

## Preprocessing interpretation

The original notebook ranks positions by CTR and reports position 1 as highest, but its selection cell explicitly filters raw `position == 2`. The rebuild preserves that deliberate choice. It applies minimum impressions 1000, minimum clicks 5, the same eight rounded quantiles, nearest-CTR selection without replacement, and ascending-CTR order. The selected IDs remain fixed, even if a future dataset would select different quantiles; validation raises an error rather than silently changing them.

`all.csv` lacks an explicit campaign/logging-policy column. The user identifies it as campaign `all` / policy `random`. Preprocessing records this provenance assertion, checks all supplied reference counts, and checks the uniform 0.0125 propensities. This corroborates but cannot independently prove file provenance. The primary data documentation uses raw positions 1,2,3; no package reindexing is applied.
