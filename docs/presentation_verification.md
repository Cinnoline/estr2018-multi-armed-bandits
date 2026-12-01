# Scientific verification record for the finalized presentation

Audit date: December 1, 2026. This is a scientific evidence log, not a final report. Latest delivery revision: the main speech follows only the finalized 500-run, 100,000-round slides, targets 4:50 of oral presentation, and assigns simultaneous writing to the non-speaking partner. No numerical experiment is rerun for that revision. Only Markdown deliverables are changed. The finalized six-page PDF and all non-Markdown project files are frozen. All six PDF pages were inspected visually by streaming Poppler page images to the viewer, without writing a render into the repository. The proposal, corresponding TeX, prior scripts, current source, and actual figure assets/generation code were inspected. No LaTeX build or figure-generation runner was invoked.

## Evidence categories

**Implementation fact** means verified source/config behavior. **Executed result** means a value in saved records or a genuinely executed new run. **Deduction** means mathematics from those rules and fitted rates. **Illustration** means a hypothetical example, not an observed trajectory. **Hypothesis** means a plausible mechanism consistent with diagnostics but not a causal test. **Proposed** means no corresponding current OBD experiment was executed.

## Verification matrix

| Claim or result | Source | Verification method | Status | Interpretation |
|---|---|---|---|---|
| Hugging Face dataset | User-confirmed `zozonext/open-bandit/random/all/all.csv`; public file/API | Compared published SHA-256 and exact byte size with local CSV | Verified provenance | Matching source file, not a browser-download timestamp |
| Original provider and feedback | ZOZO release and authors' OBD README | Read primary documentation | Verified reference | Platform-displayed fashion items and clicks |
| Campaign/logging/position | Config, raw propensities, public matching path | Confirmed all/random/position 2 and propensity 0.0125 | Verified | Raw CSV itself has no campaign/policy label |
| Original observed action space | Raw in-memory aggregation | 80 unique IDs, min 0, max 79; uniform propensity 1/80 | Verified | Provider page's 0–80 wording is not used to infer 81 observed arms |
| Selected IDs and selection rule | `data/scripts.ipynb`, `configs/selection.json`, preprocessing | Reconstructed eligible quantile selection from full raw aggregation | Verified implementation/result | 79 eligible items; eight selected, not an optimized K theorem |
| Impressions, clicks, CTRs | Raw CSV and processed CSVs | New read-only raw pass with 250k chunks; count-ratio and checkpoint checks | Verified | 45,505 selected impressions, 176 clicks |
| Timestamp usage | Preprocessing and selected daily CSV | Read code and outputs | Descriptive only | Daily aggregation is not replay or proof of stationarity |
| Bernoulli rewards | `environment.py` | Read chosen-probability uniform-threshold draw | Verified implementation | Fresh rewards conditional on selected action and history |
| Historical consumption/replay | Environment and every active experiment runner | Inspected data flow and selection paths | Not implemented | No chronological/action-matching replay or no-replacement consumption |
| Initialization | `BatchedPolicy.select` | Read first K randomized-order actions | Verified | One pull per arm for every tested policy |
| Random | Random branch | Uniform subsequent arm draws | Verified implementation | Feedback is not used to choose later arms |
| Fixed epsilon | Config and E1/E2 specs | Checked main 0.10 and E2 values 0,.01,.03,.10,.20 | Verified | Epsilon zero is greedy, epsilon one matches Random behavior after initialization |
| Decreasing epsilon | Algorithms/config/E1/E2 | Checked min(1,cK/t), c=100 secondary; c=10,100,1000 sensitivity | Implemented and executed | No blanket regret guarantee for arbitrary c |
| UCB1 | Algorithms, saved specs, Auer Figure 1 | Checked running mean + sqrt(2 ln t / pre-round count) | Verified | Canonical coefficient, not tuned; rewards Bernoulli in [0,1] |
| Thompson prior/update | PolicySpec, posterior property, E1 spec | Checked Beta(1,1), successes/failures, sampled probabilities | Verified | No low-CTR informative prior was tested |
| Pseudo-regret | Metrics and simulation | Recomputed counts times gaps for all 25 full E1–E3 configurations | Verified arithmetic | Path-random metric; expectation is across replications |
| Main budget | Config and records | Checked M=500, T=100000 | Verified | Historical n is a different quantity |
| Main endpoints | E1 and PDF table | Recomputed mean/SD/SE/t endpoints and matched slide values | Verified executed result | Random 635.0, fixed epsilon 123.6, UCB1 593.1, Thompson 67.6 |
| Frozen figure provenance | `asset_manifest.json`, E1/E2, prepare script | Matched source hashes and read plotted arrays/labels/error construction | Verified | No regeneration or numerical replacement |
| Curve crossings | E1 arrays and line interpolation | Scanned signs after balanced initialization; computed brackets and error scale | Qualified | Two post-init reversals, not two exact known expected-regret crossings |
| Main interval method | Statistics and figure source | Verified all E1/E2 curve interval arithmetic | Verified | Approximate 95% t mean intervals, ddof=1, df499, pointwise |
| UCB1 allocation | E1 counts/final statistics | Checked fractions and regret identity | Verified result | Best arm 16.94% overall; 19.23% in last tenth |
| UCB1 bonuses and mean indices | E1 empirical means and next-round bonus diagnostics | Calculated full index comparisons | Verified result | Relative bonuses nearly offset empirical top-two mean difference |
| Longer pilot | `results/data/pilot/E1.json` | Read 100k/200k/300k checkpoints and diagnostics | Previously executed | M=64; separate from main M=500 cohort |
| Earlier long-horizon preparation | Existing modules, temporary in-memory count snapshots | Earlier preparation executed UCB1 and Thompson through 1m with 64 runs each | Previously recorded; outside this talk | Retained separately for a future report, not rerun or quoted in the 100,000-round speech |
| Reward gaps | E3 runner/config/records | Verified three actual pairs and all raw regret/count identities | Implemented and executed | Competitor variance changes; not a gap-only intervention |
| Wilson CTR intervals | Statistics and selected CSV | Recomputed all endpoints | Implemented and executed | Marginal approximate binomial intervals, no selection correction |
| Historical bootstrap | E4 runner/records | Inspected binomial equivalent and checked outer means/inner SE arithmetic | Implemented and executed | 20 outer x 50 inner x 50k; 20k separate CTR diagnostics |
| Nested uncertainty | E4 payload | Verified mean-of-outer-means arithmetic and grouping | Qualified | Outer spread includes residual inner noise; mean CI is not a population performance guarantee |
| Alternate eight-arm sets | Active source/config scan | No such runner or saved current OBD instance found | Proposed | Do not claim completed real-data set sensitivity |
| Transformed OBD gap vectors | Active source/config scan | No such executed active experiment | Proposed | Archived synthetic instances are a different project stage |
| Final report status | `report/` and archived report | Inspected active directory and archived synthetic report | No current final report | Do not reuse old synthetic findings as OBD evidence |

## Dataset provenance and observed counts

User confirmed the [Hugging Face random/all folder](https://huggingface.co/datasets/zozonext/open-bandit/tree/main/random/all). Independently, [the public file page](https://huggingface.co/datasets/zozonext/open-bandit/blob/main/random/all/all.csv) and the read-only API `https://huggingface.co/api/datasets/zozonext/open-bandit/tree/main/random/all?expand=true` report size 695,501,426 and SHA-256:

`f24fdf91e38de41dcd15f2482279358766556be04155b35882e327b465d104b7`.

The local CSV matches both. File last-commit metadata is `57a688e61621780528b03984990e3cf6ebc7a993`. No full dataset was downloaded again. The local file has 1,374,327 rows dated November 24–30, 2019. Selected data are at position 2. All 80 observed IDs are 0–79. Of those, 79 meet the selection thresholds. The provider page says 0–80 in one place; the authors' README describes the action range as 0–79. Use observed counts and record that documentation inconsistency rather than assume an extra logged arm.

The new raw pass used `aggregate_csv(..., chunksize=250000)` and `selected_statistics(...)` in memory, not the exporting `preprocess` runner. Position totals are (458005,1622), (458158,1590), (458164,1556) for (impressions,clicks) at positions 1,2,3. Position 1 has the largest aggregate CTR; position 2 is retained from the user's explicit selection. Eligibility requires at least 1,000 impressions and five clicks; nearest distinct items to eight eligible-CTR quantiles reproduce the selected order.

| Item | Impressions | Clicks | CTR (%) | Wilson 95% interval (%) |
|---:|---:|---:|---:|---|
|---:|---:|---:|---:|---|
| 71 | 6145 | 5 | 0.081367 | [0.034760,0.190347] |
| 74 | 5509 | 7 | 0.127065 | [0.061565,0.262070] |
| 16 | 5886 | 13 | 0.220863 | [0.129123,0.377537] |
| 76 | 5308 | 15 | 0.282592 | [0.171334,0.465761] |
| 53 | 5660 | 21 | 0.371025 | [0.242808,0.566562] |
| 37 | 5506 | 25 | 0.454050 | [0.307746,0.669441] |
| 47 | 5825 | 32 | 0.549356 | [0.389415,0.774477] |
| 60 | 5666 | 58 | 1.023650 | [0.792738,1.320927] |

## Main arithmetic and uncertainty

The main E1 mean regrets and approximate 95% t intervals are:

| Policy | Mean | 95% mean CI |
|---|---:|---|
| Random | 634.978743 | [634.899707,635.057778] |
| Fixed epsilon 0.10 | 123.649067 | [115.443750,131.854384] |
| UCB1 | 593.115244 | [592.737043,593.493446] |
| Thompson | 67.623385 | [66.514919,68.731850] |

For all 25 full E1/E2/E3 configurations, raw counts sum to T and count-based regret matches saved run regrets within floating-point tolerance. Mean, sample SD, SE, and t endpoints were recomputed from saved final per-run regrets. E1/E2 curves also satisfy SE=SD/sqrt(500) and mean +/- t_(.975,499) SE at every stored checkpoint. Their mean pseudo-regret arrays are nondecreasing. Exact critical value is 1.964729391. E4 stores conditional inner summaries rather than all inner trajectories; their SD/SE and t49 endpoint arithmetic was checked, but raw inner paths cannot be independently reconstructed from the payload alone without replaying the simulation.

For Random, the analytic mean is

$$100000\left(0.0102364984116-0.00388746009113\right)=634.903832045.$$

The first eight balanced initial pulls have that same average loss, so the formula includes initialization. The observed 634.978743 is about 1.86 Monte Carlo standard errors above this expectation, within its nominal interval. Do not confuse small pseudo-regret variation for Random with the larger variance of realized click totals.

For fixed epsilon, the exact expected explicit exploration loss rate after initialization is 0.000634904. The saved E1 explicit-branch loss is 63.506129 of total 123.649067. Other loss arises from initial coverage and mistaken exploitation. Zero values of `exploration_pulls` for UCB1 and Thompson are a diagnostic naming convention: that field only tracks epsilon's random branch, not all conceptual exploration.

## Actual UCB1 endpoint support

Across-run mean next-decision bonuses are [0.04631435,0.04586262,0.04494654,0.04429232,0.04341426,0.04256274,0.04163316,0.03688440] in selected item order. This diagnostic uses counts at T and log(T+1). Mean empirical values for items 47/60 are 0.00549417/0.01024395. Thus their mean indices are 0.04712733/0.04712835, nearly equal. This supports the relative-optimism explanation. These are not individual-run trajectories or claims of exact equalization at every time.

UCB1's mean allocation is [0.107362,0.109493,0.114010,0.117409,0.122225,0.127170,0.132923,0.169408]. Last-tenth optimal fraction is 0.192265. Its final means are close to the fitted CTRs, contradicting a literal “all estimates stay zero” endpoint story. Thompson allocates 0.897589 cumulatively and 0.979640 in the last tenth to the optimum. Fixed epsilon gives 0.805229 and 0.897968 respectively. These measurements support different learning efficiencies without establishing universal superiority.

## Curve-intersection verification

Let D=epsilon mean regret minus Thompson mean regret. Negative means epsilon lower.

| Bracket | D at left/right | Approximate linear-plot root | Interpretation |
|---|---|---:|---|
| 3–4 | -0.00011510 / +0.00007070 | 3.62 | Initialization-order Monte Carlo fluctuation; equality returns at round 8 |
| 16–18 | +0.00016564 / -0.00024137 | 16.81 | First post-initialization reversal; tiny relative to uncertainty |
| 14882–16167 | -0.05683423 / +0.88181790 | 14959.81 | Later post-init reversal; sparse-checkpoint bracket, not exact crossing time |

The stored piecewise-linear curves therefore have two post-initialization sign reversals, plus a pre-initialization artifact and exact equality at 8. Additional oscillations between unrecorded rounds cannot be excluded. Pointwise approximate independent-mean difference margins are 1.96*sqrt(SE_epsilon^2+SE_TS^2): at 16/18 they are 0.000992/0.001127; at the later bracket 2.868/3.058. Both bracket endpoints are compatible with either expected ordering. These intervals are not a multiple-comparison correction or simultaneous inference about crossing locations.

The early meaningful ordering is consistent with epsilon concentrating quickly after rare clicks: at 1k, cumulative optimal selection is 0.252158 versus 0.165088 for Thompson. At 20,727 it is 0.598675 versus 0.660602. At 100k, D is 56.025682, much larger than the tiny early differences. A posterior-learning explanation is plausible and supported by allocation diagnostics; the exact cause of each crossing was not causally isolated. The 0–100k slide cannot visually resolve the round-17 reversal. Do not invent a precise two-phase theorem from those intersections.

## Independent mathematical checks and Gemini corrections

| Gemini statement or implication | Corrected interpretation | Category and support |
|---|---|---|
| Large bonuses overwhelm means, so UCB1 is effectively random | Compare full index differences. A common large bonus cancels. Measured unequal bonuses almost offset the top-two empirical difference | Deduction plus E1 endpoint diagnostics |
| Every empirical mean stays zero because rewards are rare | Early zeros are common; endpoint empirical means are near fitted probabilities | Executed diagnostics |
| Low absolute CTR alone explains poor UCB performance | Small gaps and a variance-insensitive radius are relevant; a common shift in all means cancels in index comparisons. Bernoulli variance also changes with reward scale | Mathematical qualification |
| Bonus must shrink below the gap before any learning | Not necessary. Solving b=gap gives a reference scale, not a stopping time or convergence guarantee | Deduction, confirmed by gradual allocation improvement before 1m |
| 40%–60% synthetic examples are a clean comparison | They may also have much larger gaps; changing mean scale, gaps, and variances is confounded | Experimental-design limitation |
| An informative low-CTR prior explains our Thompson result | Actual prior is uniform Beta(1,1). Informative alternatives are untested | Implementation fact |
| Alpha and beta are observed click/non-click counts | They are prior/posterior shape weights; observations increment them. They are not the historical counts used to calibrate the world | Bayesian update, R5 |
| Every new failure always narrows a Beta distribution | Mean decreases, but variance is not monotonically decreasing for every possible observation. For example, Beta(100,1) to Beta(100,2) after a failure increases variance | Mathematical counterexample using Beta variance |
| One or two successes identify the better true arm | They shift posterior evidence but cannot guarantee the unknown ranking | Bayesian interpretation, R5 |
| Identical zero-click histories distinguish the better true arm | They give identical posterior laws and no ranking information beyond model symmetry | Deduction |
| The best historical CTR is the known true real-world mean | It is the fixed simulator truth conditional on calibration; population uncertainty and selection remain | Model distinction |
| A confidence bonus and one standard deviation are comparable at equal coverage | They are different quantities. Variance gives scale intuition, not matched-level intervals | Probability distinction |

Useful verified calculations:

- Equal-allocation reference bonus at t=100k,n=12500: 0.042919321; top-two gap 0.004742936; ratio about 9.05. This allocation is illustrative, unlike the actual uneven counts above.
- At fixed reference t=100k, 2 ln(t)/gap^2 = 1,023,578.43. This is not an actual stopping time or necessary identification threshold. A formal UCB1 regret proof uses more than this elementary scale equation.
- Bernoulli sample-mean SD is sqrt(p(1-p)/n) for fixed-size independent samples. UCB1's radius is not claimed to be a one-SD interval.
- Beta(1,201) follows 200 total failures from Beta(1,1); mean 1/202 and tail above .03 about .0022. This is an illustration, not a measured arm trace.
- Once the greedy action is correctly optimal, epsilon=.1,K=8 gives optimal selection .9125 and inferior selection .0875, not .9 and .1.

Academic support is identified in [the Q&A reference list](../presentation/mathematical_qa.md): Auer Theorem 1/Figure 1/Fact 1; Lattimore–Szepesvári Chapters 4,5,7; Sutton–Barto Chapter 2; Russo et al. Chapter 3; Bubeck–Cesa-Bianchi Section 2.2; and primary OBD documentation. Theorem 1 is finite-time and logarithmic in T for fixed positive gaps, not a finite-horizon performance ranking. The adaptive-count union step must not be skipped when interpreting a fixed-n Hoeffding inequality.

## Follow-up and documentation discrepancies

E3 and E4 are executed; “Follow-up” on the slide is a route to further discussion, not a promise to implement them later. Alternate eight-arm sets and synthetic transformations remain proposals in the current OBD project. Old archived report/research-plan numbers concern synthetic instances and are excluded from current empirical conclusions. Active `report/` is empty. Older plan text still describes a five-frame talk; the finalized PDF has six pages. Earlier file locations in historical audit documents describe their original stage, not the current layout.

The existing `experiments/verify_presentations.py` remains unchanged. The complete speech is now restored in `script.md`, and its six spoken passages exactly match the annotated copy in `speaker_notes.md`; the earlier navigation-only format is no longer used. That helper still has an old short-talk word-count threshold, so it is not the timing authority for the requested 4:50 oral schedule. Current checks independently confirm the six slide titles/order, matching passages, source-record scope, links, and preservation. No Python change is made under the Markdown-only restriction.

The frozen title retains team-name placeholders and is not edited. The current delivery plan uses the user-requested 4:50 oral assumption, with Presenter A speaking on pages 1–4 and Presenter B on pages 5–6. The other partner writes concurrently. No silent writing allowance is added. Optional shortening instructions are retained only for a separately requested 4:30 delivery.

## Additional experiment execution and preservation

In the earlier preparation phase, the UCB1/Thompson long check ran 64 independent replications through 1m with distinct stable seeds. Those numbers are retained for later report work and excluded from the revised main speech. The current two-presenter script revision runs no experiment. Details, windows, allocation, bonus diagnostics, uncertainty and complete reproducible code are in [additional_experiment_results.md](additional_experiment_results.md). No E3/E4 rerun was needed; their sufficient existing results were reverified. No export runner, notebook execution, test-writing change, plotting, or LaTeX compilation was used. Python project imports used PYTHONDONTWRITEBYTECODE=1 and `-B`.

A pre-task snapshot recorded SHA-256 and size for all 291 non-Markdown project files, including data and archived artifacts, excluding internal Git storage. Final completion requires exact file-set and checksum equality against that snapshot. The final checksum result is appended below after all document checks.


## Latest two-presenter revision check

The current exact speech has 591 marked spoken words, plus one brief handover cue. At approximately 126 words/minute, the marked text is about 281.4 seconds. The 4:50 schedule leaves about 8.6 seconds for natural slide changes and the handover. The assigned page slots are 10,40,40,65,80,55 seconds, totaling 290 seconds. These are rehearsal estimates, not measured delivery.

Writing is concurrent: B prepares W1 during page 3 and W2/W3 during page 4 while A speaks; A adds W4 during B's opening page-5 comparison. Writing durations are readiness deadlines inside those slots, not added speech time. The main speech contains no million-round or other experimental horizon, and its endpoint values remain the displayed E1 values at 100,000 rounds. Page 6 interprets the existing E2 chart under the same main budget. E3/E4 are described only as the already-completed wider-project follow-up methods.

The numerical values and experiment configurations above were checked during the earlier evidence audit and are not regenerated here. The latest preservation and document-consistency outcome is appended below after checking the Markdown edits.

**Latest revision verification passed:** all 291 non-Markdown files retain identical paths and SHA-256 hashes. No experiment, export, plotting, or LaTeX command was run. The complete script and annotated notes have identical six-page spoken passages (591 marked words). All local document links resolve and stored Python snippets compile without execution. The 290-second oral schedule uses concurrent partner writing and only the displayed 100,000-round main evidence; older longer-horizon results are not in the speech. The optional shortening removes 45 words without counting any handwriting-time saving. Timing is a rehearsal target, not an observed delivery.
