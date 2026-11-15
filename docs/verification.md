# Verification record: OBD implementation and preliminary talk

This is an execution checklist, not a final academic report. Verified on 15 November 2026.

## Data and preservation

- Raw file: 1,374,327 rows; 695,501,426 bytes. Raw SHA-256 matches the pre-cleanup checksum in [audit.md](audit.md). The manually selected `data/scripts.ipynb` hash also matches. No raw observation was deleted or edited.
- Raw position 2, fixed IDs [71,74,16,76,53,37,47,60]: all eight impression/click checkpoints and rounded CTR checks passed. Exact probabilities are count ratios, not copied rounded constants. Totals: 45,505 impressions, 176 clicks.
- The original proposal PDF, proposal source, and exact template copy remain preserved. The supplied root template was populated and moved under `presentation/`. Known obsolete generated files were archived recoverably under `.archive/2026-11-15-legacy/`; no broad deletion, Git reset, or restoration of prior user deletions was used.
- Preprocessing is chunked and uses only five columns, reconstructs the original quantile procedure, records raw/data-selection provenance, and writes all-position, per-item, selected, and daily summaries.
- A second complete raw-data pass with a different chunk size (250,000 instead of 100,000) reproduced every processed CSV and the environment metadata exactly.

## Implementation checks

- **18 unit/integration tests passed.** They cover Bernoulli endpoint/distribution behavior, action validity, empirical means, epsilon 0/1, tie handling, UCB initialization/index arithmetic, Beta posterior updates, regret/count identity, exact seeded reproducibility, zero-click/short-horizon handling, analytically predictable random/tied environments, preprocessing, actual fitted probabilities, interval arithmetic, and nested grouping.
- The test suite initially caught a floating-point Wilson lower endpoint slightly above zero for zero successes. The implementation now explicitly returns exact zero/one at the binomial boundaries; the corrected test passes.
- The simulator checks time-sum versus count-based pseudo-regret for every batch. Policies never receive the environment probability vector.
- `verify_results.py` checked all 25 full E1-E3 policy/configuration records: counts, successes, regret identities, means, SD/SE/t intervals, reward averages, late optimal fractions, and allocations. It separately checked E4's outer/inner summary arithmetic and preserved raw inputs.
- Full E1 UCB1 and Thompson Sampling were replayed at 500 runs and 100,000 decisions. Their complete simulation records reproduced exactly (excluding recorded wall time).

## Executed studies

- Complete quick pipeline: E1-E4, 24 runs / 3,000-round bandit budgets; nested quick E4 is separately configured.
- Separately labeled E1 pilot: five policies, 64 runs each, 300,000 decisions. The pilot decision is recorded in [research_plan.md](research_plan.md).
- Full E1: five policies, 500 runs each, 100,000 decisions.
- Full E2: five fixed-epsilon and three decreasing-epsilon settings, 500 runs each, 100,000 decisions.
- Full E3: three actual item pairs, four policies each, 500 runs, 100,000 decisions.
- Full E4: 20,000 bootstrap vectors for CTR diagnostics; nested comparisons for fixed epsilon, UCB1, Thompson use 20 outer vectors x 50 inner runs x 50,000 decisions. Inner standard errors and outer-mean distributions remain separate. The 20 outer means include finite inner simulation noise.
- All result plots derive from executed JSON/CSV records. No old synthetic result or invented observation supplies a current plot.

## Notebook, presentation, and interpretation

- The guided notebook ran **all eight code cells in order from a fresh Jupyter kernel** and retained rich outputs. Default execution reads included full results and recomputes small correctness examples; `RECOMPUTE=True` reruns the configured suite.
- The preliminary Beamer source compiled with TeX Live/latexmk to **five 16:9 slides**. All pages were rendered and visually inspected. The log has no overfull boxes or missing figures. The supplied 12pt fonts, navy/teal colors, margins, footline, and five-frame structure are retained. Two result assets and the numeric table are generated from executed E1/E2 records.
- The presentation date is December 2, 2026. Team-name placeholders remain deliberately unfilled. The 448-word script targets 4.5 minutes with plot explanation/pauses and includes separate Q&A preparation.
- Historical Wilson intervals, conditional Monte Carlo t intervals, UCB bonuses, and bootstrap sensitivity have distinct labels and meanings. Pointwise intervals are not simultaneous bands or selection-adjusted population guarantees.
- No final assessment report, comprehensive Markdown report, report-specific figure composite, or synthetic experimental extension was created. Offline replay and number-of-arms studies remain intentionally omitted.

## Limits

The raw CSV does not encode the declared random/all label, though uniform propensities and counts match it. Historical IID assumptions, stationarity, finite clicks, and original selection remain limitations. Beta(1,1) is the only Thompson prior tested. The nested sensitivity conditions on the fixed items and does not correct the original selection. The primary horizon is finite, and no asymptotic rate or general policy ranking is inferred from it. Dependency versions and seeds are recorded; different library versions may change exact random draws.
