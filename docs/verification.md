# Verification record

Completed on 2026-11-13. This record distinguishes mathematical checks, software execution, and document inspection.

## Software and experiments

- All 52 final policy/configuration combinations executed with 512 replications. Main horizon: 30,000. Gap, arm-count, and parameter studies: 15,000. Horizon comparisons use recorded prefixes of main trajectories.
- All six fixed-sample concentration configurations executed, each with 100,000 independently generated binomial counts.
- The complete quick profile also executed successfully, and its figures were generated to a separate ignored directory.
- Eleven `unittest` correctness tests passed: invalid means, deterministic Bernoulli endpoints, Beta posterior updates, a known UCB index decision, balanced initialization, uniform ties and strict winners, tied optimal arms, seed reproducibility, regret identity, the analytic random baseline, Student-t interval arithmetic, and exact-binomial versus Hoeffding tails. Some tests cover multiple related properties.
- `experiments/verify_results.py` checked all 52 saved configurations' action counts, regret identities, standard deviations, standard errors, and Student-t interval endpoints.
- The full final main UCB1, Thompson Sampling, and decreasing-epsilon configurations were replayed. All saved records matched exactly, including curves and per-replication results.
- Every summary CSV row was checked against the result JSON. Main rounded report values were checked against the recorded numbers. The exact concentration probabilities were below their Hoeffding upper bounds.
- The guided notebook executed all nine code cells in order from a fresh Jupyter kernel, with rich figure and numerical outputs retained. Its default uses saved final results, runs small fresh correctness examples, and allows full recomputation with `RECOMPUTE=True`. This is not a claim that default notebook execution reruns the entire final experiment suite.

## Statistical interpretation

- Monte Carlo intervals use independent runs and approximate Student-t intervals for the mean. They are pointwise, not simultaneous, and carry no multiple-testing correction.
- Concentration proportions use Wilson score intervals. At n=500, zero observed events are explicitly distinguished from a zero true event probability.
- Algorithms use independent streams, not paired common random numbers. Horizon checkpoints within a trajectory are correlated.
- Rare decreasing-epsilon failures create skewness, documented through mean/median/standard deviation differences and retained per-run outcomes. We do not claim exact coverage or statistical significance.
- No asymptotic theorem is inferred from finite curves. The UCB1 guarantee is cited as an external theorem with its assumptions. The decreasing schedule receives no unsupported logarithmic guarantee.

## Documents and visuals

- The academic report compiled using TeX Live/latexmk with BibTeX references. The complete PDF was checked to have four A4 pages including references, with 11-point body text and one-inch margins. Pages were rendered and visually inspected. Selected figures were redesigned for legibility at report size rather than squeezing all supplementary plots into four pages.
- All scientific figures are available as PDF, SVG, and PNG and derive from saved, executed results. Plots were inspected for metric labels, uncertainty meaning, scales, legends, and zero-probability presentation.
- The six-slide presentation uses native editable charts with embedded data workbooks. Its package integrity, six-slide count, geometry/font policy, chart data references, workbook snapshots, and first-party import checks passed. Slide chart values are rounded to six decimal places for Excel compatibility, preserving the displayed precision of reported findings.
- Slide previews were inspected. LibreOffice converted the final editable presentation into a six-page PDF, whose pages were rendered for a second visual check. No claim is made that the deck was opened in Microsoft PowerPoint.
- The complete script contains 540 spoken words. At 130 words/minute it leaves roughly 50 seconds of a five-minute slot for pauses and explaining figures. Actual delivery needs rehearsal.
- The full Markdown report, short LaTeX report, README, notebook, and slides share the same executed experiment records. The source bibliography and consulted sections are documented separately.

## Reproducibility limits

The tested runtime used Python 3.14.6, NumPy 2.5.1, SciPy 1.18.1, Matplotlib 3.11.2, nbformat 5.11.1, jupyter_client 8.10.0, and ipykernel 7.4.0. Flexible requirements permit other compatible versions, but exact random draws or last-bit computations can vary across versions. The editable slide builder additionally uses the bundled JavaScript artifact runtime; the scientific experiments do not depend on it.

Names and student IDs were not provided and remain a clearly marked submission item. The repository is prepared locally; it has not been uploaded or pushed to GitHub.
