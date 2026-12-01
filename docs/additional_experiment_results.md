# Additional and supporting experimental results for later report revision

Record from the earlier December 1 preparation, retained for future report revision. **The current two-presenter rewrite executes no experiments and does not include these separate longer-horizon results in the 100,000-round presentation.** Existing numerical content below is preserved.

Verified December 1, 2026. **Markdown-only record.** Finalized slides, figures, configurations, Python, notebooks, and saved JSON/CSV records were not modified. Newly generated results below use the original fitted eight-arm environment and existing modules in isolated processes with bytecode writing disabled. They are not shown in the finalized presentation figure.

## Status and design

- E1/E2/E3/E4 full studies: previously available; numerical identities and summary arithmetic newly verified. E3 and E4 are implemented and executed, not wholly future work.
- E1 pilot through 300,000: previously available; analyzed as a separate 64-run cohort.
- UCB1 and Thompson through 1,000,000, 64 runs each: **newly generated during this task**. Same fitted probabilities, canonical UCB1, Beta(1,1) Thompson, and shared one-pull-per-arm initialization convention. Independent policy/reward streams, independent algorithms. Snapshots within a policy share trajectories and are correlated across horizons.
- Other eight-arm selections, transformed OBD gaps, all seven best-item pairs, blocked historical bootstrap, and replay: **not executed**. Archived synthetic studies predate the current OBD project and are not evidence about these fitted rates.

Original arm order: [71,74,16,76,53,37,47,60]. Probabilities come directly from `data/processed/environment.json`, equivalently clicks/impressions in `selected_arms.csv`. All intervals below are approximate two-sided Student t intervals for means with sample SD `ddof=1`, unless described as bootstrap quantiles. They are pointwise and conditional on the relevant fitted environment.

## A. Longer-horizon investigation

### Question and mathematical motivation

Does UCB1 improve its allocation as more evidence accumulates? Inspect both cumulative regret and its rate, plus optimal-arm allocation and bonuses. Lower average regret or increasing optimal selection can indicate improvement while cumulative regret remains nondecreasing. No finite trajectory proves asymptotic logarithmic growth.

### Previously available pilot

The pilot has 64 independent runs per policy and horizon 300k. For the same UCB1 trajectories:

| Horizon | Mean regret | 95% mean CI | R/T | Cumulative optimal fraction |
|---:|---:|---|---:|---:|
| 100,000 | 593.101515 | [591.997222,594.205809] | 0.005931015 | 0.169433125 |
| 200,000 | 1151.339785 | [1149.145186,1153.534383] | 0.005756699 | 0.189138906 |
| 300,000 | 1682.995008 | [1679.877276,1686.112739] | 0.005609983 | 0.206602604 |

Pilot UCB1 seed: 14803792577448571675. At 300k, the final disjoint 3,000-round window has optimal fraction 0.252151, CI [0.233565,0.270737]. The last-10% diagnostic differs from that final 3,000-round window; earlier plan wording “final window about 0.249” refers to a broader late period, not this exact window. Compare horizons within this cohort, rather than attributing a difference from the 500-run full E1 to horizon alone.

### Newly executed million-round cohort

Horizon checkpoints are 100k,200k,300k,500k,1m on the same 64 trajectories per policy. The simulator is unchanged. A temporary in-memory subclass records count/success snapshots after updates; it does not alter selection, rewards, or RNG consumption. The original simulator class binding is restored after each policy. No temporary Python or result file is created in the repository.

Environment: original eight fitted probabilities. Master seed 20182760 and stable SHA-256 labels `markdown-only:2026-12-01:long:UCB1` and `markdown-only:2026-12-01:long:Thompson Sampling`. Seeds are 12294027705076741775 and 15206453986886430927 respectively. Runtime Python 3.14.6, NumPy 2.5.1. Measured elapsed times were about 37.7s and 60.5s on this machine; runtime is not part of the scientific comparison.

Count-based checkpoint regret is used for the tables. Its difference from the simulator's cumulative floating-point sum at 1m is around 1e-8 and passed the existing 1e-7 absolute check. This is rounding, not a substantive result discrepancy.

### UCB1 - newly generated

| Horizon | Mean regret | 95% CI | R/T | Cumulative optimal fraction | Incremental mean regret | Increment 95% CI |
|---:|---:|---|---:|---:|---:|---|
| 100000 | 593.944684775 | [592.916190898, 594.973178651] | 0.005939447 | 0.168350781 | 593.944684775 | [592.916190898, 594.973178651] |
| 200000 | 1151.915040933 | [1149.544998634, 1154.285083233] | 0.005759575 | 0.188843359 | 557.970356159 | [556.163190926, 559.777521391] |
| 300000 | 1682.305779457 | [1679.183490650, 1685.428068265] | 0.005607686 | 0.206669583 | 530.390738524 | [528.461426439, 532.320050608] |
| 500000 | 2680.231174916 | [2674.149145528, 2686.313204303] | 0.005360462 | 0.236945469 | 997.925395458 | [993.647443098, 1002.203347819] |
| 1000000 | 4870.168631794 | [4857.461529316, 4882.875734272] | 0.004870169 | 0.299402656 | 2189.937456878 | [2179.788927218, 2200.085986539] |

“Increment” is relative to the preceding listed checkpoint (zero for the first row). Its interval is computed from each run’s actual regret difference, preserving within-trajectory dependence. It is not made by subtracting independent confidence limits. Interval lengths are unequal: compare rates as well as totals.

#### Allocation fractions across all pulls

| T | 71 | 74 | 16 | 76 | 53 | 37 | 47 | 60 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 0.107426 | 0.109702 | 0.114461 | 0.117890 | 0.121685 | 0.127477 | 0.133007 | 0.168351 |
| 200000 | 0.100953 | 0.103950 | 0.109885 | 0.114259 | 0.119856 | 0.127362 | 0.134892 | 0.188843 |
| 300000 | 0.096019 | 0.099255 | 0.106047 | 0.111192 | 0.118287 | 0.126485 | 0.136046 | 0.206670 |
| 500000 | 0.088783 | 0.092554 | 0.100167 | 0.106239 | 0.114543 | 0.124112 | 0.136656 | 0.236945 |
| 1000000 | 0.076524 | 0.080283 | 0.089046 | 0.095749 | 0.106266 | 0.118242 | 0.134488 | 0.299403 |

#### Mean next-decision bonuses (log(T+1), counts at T)

| T | Minimum | Maximum | Item 47 | Item 60 |
|---:|---:|---:|---:|---:|
| 100000 | 0.036999497 | 0.046300535 | 0.041619498 | 0.036999497 |
| 200000 | 0.025435034 | 0.034774564 | 0.030089629 | 0.025435034 |
| 300000 | 0.020175425 | 0.029593244 | 0.024865584 | 0.020175425 |
| 500000 | 0.014888404 | 0.024316643 | 0.019602973 | 0.014888404 |
| 1000000 | 0.009608857 | 0.019004027 | 0.014337145 | 0.009608857 |

These are actual UCB1 diagnostic bonuses, not a common assumed value for all arms. The snapshot is the hypothetical index immediately after the checkpoint, before one further decision.

Final 10% optimal selection: mean 0.403297813, 95% CI [0.397462902,0.409132723].
Final disjoint-window optimal selection: mean 0.417696875, 95% CI [0.401991214,0.433402536].

### Thompson Sampling - newly generated

| Horizon | Mean regret | 95% CI | R/T | Cumulative optimal fraction | Incremental mean regret | Increment 95% CI |
|---:|---:|---|---:|---:|---:|---|
| 100000 | 68.124272425 | [64.691909273, 71.556635578] | 0.000681243 | 0.895881563 | 68.124272425 | [64.691909273, 71.556635578] |
| 200000 | 76.641459912 | [73.209472694, 80.073447130] | 0.000383207 | 0.941260703 | 8.517187487 | [7.660160053, 9.374214920] |
| 300000 | 81.634412316 | [78.180055643, 85.088768990] | 0.000272115 | 0.958254531 | 4.992952404 | [4.529088856, 5.456815953] |
| 500000 | 88.137915334 | [84.657384599, 91.618446068] | 0.000176276 | 0.972951187 | 6.503503017 | [5.981943625, 7.025062409] |
| 1000000 | 97.171139189 | [93.595271899, 100.747006478] | 0.000097171 | 0.985073578 | 9.033223855 | [8.372149151, 9.694298559] |

“Increment” is relative to the preceding listed checkpoint (zero for the first row). Its interval is computed from each run’s actual regret difference, preserving within-trajectory dependence. It is not made by subtracting independent confidence limits. Interval lengths are unequal: compare rates as well as totals.

#### Allocation fractions across all pulls

| T | 71 | 74 | 16 | 76 | 53 | 37 | 47 | 60 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 0.007797 | 0.008693 | 0.010689 | 0.012155 | 0.016171 | 0.018719 | 0.029894 | 0.895882 |
| 200000 | 0.004297 | 0.004891 | 0.005989 | 0.006787 | 0.008927 | 0.010650 | 0.017199 | 0.941261 |
| 300000 | 0.003030 | 0.003471 | 0.004232 | 0.004833 | 0.006301 | 0.007605 | 0.012273 | 0.958255 |
| 500000 | 0.001951 | 0.002223 | 0.002758 | 0.003144 | 0.004103 | 0.004934 | 0.007935 | 0.972951 |
| 1000000 | 0.001063 | 0.001211 | 0.001533 | 0.001711 | 0.002273 | 0.002764 | 0.004371 | 0.985074 |

Final 10% optimal selection: mean 0.997826563, 95% CI [0.997566665,0.998086460].
Final disjoint-window optimal selection: mean 0.998028125, 95% CI [0.997759147,0.998297103].

### Interpretation and limitations of the new check

UCB1's average regret drops from about 0.005939 at 100k to 0.004870 at 1m. Best-arm cumulative allocation rises from 16.84% to 29.94%, and its final-10% optimal selection is 40.33%. Its incremental regret per round declines from about 0.005580 in (100k,200k] to 0.004380 in (500k,1m]. It is learning gradually, yet still spends substantial effort on suboptimal arms. No sudden improvement at a supposed one-million-pull threshold is observed or predicted.

Thompson's 1m mean regret is 97.17 and final-10% optimal selection 99.78%. The algorithms' difference remains substantial in this fitted instance. The analytic Random expectation at 1m is 6,349.038320; this is a mathematical baseline, **not a newly simulated Random run**. Fixed epsilon was not rerun at 1m; the prior 300k pilot provides a separate comparison. Only 64 replications were used in the new check, not the slide's 500. None of these claims establishes a universal ranking or behavior beyond 1m.

### Reproducible code actually used

Run from the repository root with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B` and feed this code through standard input, or paste it into an external scratch environment. It reads the current modules and records only Markdown outside the repository. It does not call any export runner. The emitted scratch report interleaves checkpoint diagnostic paragraphs with table rows; the tables above reorganize the same output for readability. Thompson's emitted *hypothetical* UCB bonuses are not used by Thompson and are not interpreted as its uncertainty rule.

```python
import sys,json,platform,time
from pathlib import Path
import numpy as np
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT/'src'))
import mab_project.simulation as sim
from mab_project.algorithms import PolicySpec
from mab_project.statistics import mc_summary
p=np.array(json.loads((ROOT/'data/processed/environment.json').read_text())['probabilities'])
gap=p.max()-p; targets=[100000,200000,300000,500000,1000000]
original=sim.BatchedPolicy
output=['# Newly executed long-horizon results: 2026-12-01','','64 independent runs per policy, stationary original eight-arm environment.','Python '+platform.python_version()+', NumPy '+np.__version__+'. Seeds use the project stable_seed helper.','']
for name,kind in [('UCB1','ucb1'),('Thompson Sampling','thompson')]:
    captured={}
    class SnapshotPolicy(original):
        def update(self, actions, rewards):
            super().update(actions,rewards)
            step=int(self.counts[0].sum())
            if step in targets:captured[step]=(self.counts.copy(),self.successes.copy())
    seed=sim.stable_seed(20182760,'markdown-only:2026-12-01:long:'+name)
    sim.BatchedPolicy=SnapshotPolicy
    started=time.perf_counter()
    try:
        result=sim.simulate(p,PolicySpec(name,kind),1000000,64,seed,checkpoints=targets)
    finally:sim.BatchedPolicy=original
    output += ['## '+name,'','Seed: '+str(seed)+'. Elapsed seconds: '+str(round(time.perf_counter()-started,2))+'.','',
       '| Horizon | Mean regret | 95% CI | R/T | Cumulative optimal fraction | Incremental mean regret | Increment 95% CI |',
       '|---:|---:|---|---:|---:|---:|---|']
    previous=np.zeros(64)
    for h in targets:
        counts,successes=captured[h];values=counts@gap
        rs=mc_summary(values);inc=mc_summary(values-previous);opt=mc_summary(counts[:,-1]/h)
        output.append(f"| {h} | {rs['mean']:.9f} | [{rs['low']:.9f}, {rs['high']:.9f}] | {rs['mean']/h:.9f} | {opt['mean']:.9f} | {inc['mean']:.9f} | [{inc['low']:.9f}, {inc['high']:.9f}] |")
        output += ['',f"At T={h}, mean allocation by IDs [71,74,16,76,53,37,47,60]: {np.mean(counts/h,axis=0).tolist()}.",
          f"Mean hypothetical next-round canonical bonus: {np.mean(np.sqrt(2*np.log(h+1)/counts),axis=0).tolist()}.",
          f"Cumulative optimal fraction 95% CI: [{opt['low']:.9f}, {opt['high']:.9f}].",'']
        np.testing.assert_array_equal(counts.sum(axis=1),h)
        if h==1000000:np.testing.assert_allclose(values,result['replicate_final']['regret'],atol=1e-7)
        previous=values
    output += ['', 'Final 10% optimal selection: '+str(result['final']['late_optimal']),
      'Final disjoint-window optimal selection: '+str(result['windows'][-1]['optimal_probability']),'']
    Path('/tmp/mab-new-long-results.md').write_text('\n'.join(output)+'\n')
    print(name,'completed at',1000000,'rounds; final regret',result['final']['regret'],flush=True)

```

## B. Real-data-calibrated reward-gap sensitivity

**Status:** previously implemented and executed; rechecked now, not rerun. E3 uses the actual item pairs (60,47), (60,37), (60,71). Best probability remains 58/5666, K=2, T=100k, M=500. Policies are Random, fixed epsilon 0.10, canonical UCB1, and Beta(1,1) Thompson. Each starts with one pull per arm. Pair probabilities are looked up from the original fitted vector, not synthetically transformed.

Question: how do gap changes affect both identification and loss? For two arms, $R_T=\Delta N_{\rm sub}(T)$. Holding the best arm fixed changes the competitor and its variance. This compares empirical instances rather than a pure gap effect with all nuisance quantities fixed.

| Pair | Gap | Policy | Seed | Mean regret | 95% mean CI | Mean inferior pulls | Last-10% optimal fraction |
|---|---:|---|---:|---:|---|---:|---:|
|---|---:|---|---:|---:|---|---:|---:|
| 60-47 | 0.004742936 | Random | 3689496325639611325 | 237.190093 | [237.128986,237.251200] | 50009.126 | 0.499646 |
| 60-47 | 0.004742936 | Fixed epsilon=0.10 | 13302313370622569686 | 33.563967 | [31.404786,35.723147] | 7076.622 | 0.950073 |
| 60-47 | 0.004742936 | UCB1 | 8197401440354527358 | 186.372605 | [185.899991,186.845219] | 39294.774 | 0.651333 |
| 60-47 | 0.004742936 | Thompson Sampling | 12021885115806351007 | 13.558764 | [12.738621,14.378908] | 2858.728 | 0.994375 |
| 60-37 | 0.005695997 | Random | 15827743327245757954 | 284.715226 | [284.632979,284.797472] | 49985.142 | 0.500172 |
| 60-37 | 0.005695997 | Fixed epsilon=0.10 | 17435018366002181179 | 36.271085 | [34.432089,38.110080] | 6367.820 | 0.950050 |
| 60-37 | 0.005695997 | UCB1 | 17124929136566532733 | 212.574180 | [212.003694,213.144666] | 37319.924 | 0.676798 |
| 60-37 | 0.005695997 | Thompson Sampling | 16402044550502826452 | 11.760605 | [11.244717,12.276493] | 2064.714 | 0.996299 |
| 60-71 | 0.009422829 | Random | 11131235942331643680 | 471.203987 | [471.071370,471.336604] | 50006.638 | 0.500016 |
| 60-71 | 0.009422829 | Fixed epsilon=0.10 | 1381589172390855108 | 48.858366 | [48.368497,49.348235] | 5185.106 | 0.950165 |
| 60-71 | 0.009422829 | UCB1 | 7971141347883676462 | 285.049710 | [284.482485,285.616935] | 30250.970 | 0.764838 |
| 60-71 | 0.009422829 | Thompson Sampling | 6181810948309531982 | 7.561990 | [7.409633,7.714346] | 802.518 | 0.998812 |

UCB1 and Thompson select the better arm more often late in the run as this gap grows. Random remains near its 0.5 reference, and fixed epsilon remains near its 0.95 correct-ranking ceiling. UCB1's inferior pulls fall from 39,294.8 to 30,251.0, while regret rises from 186.37 to 285.05 because each error costs more. Thompson's inferior pulls and regret both fall. Thus “smaller gap implies higher regret” is not an unconditional finite-horizon conclusion. For fixed epsilon and a correct greedy ranking, its best-arm probability approaches 0.95 when K=2, versus 0.9125 for K=8. Do not compare those two settings as if only the gap changed.

The following is a standalone reproduction of E3 through the existing simulator, without invoking exporters. It is supplied as code for future reproduction; E3 was verified from saved records in this task, not rerun.

```python
# From repository root: PYTHONDONTWRITEBYTECODE=1 python -B
import sys,json
from pathlib import Path
sys.path.insert(0,'src')
from mab_project.algorithms import PolicySpec
from mab_project.simulation import simulate,stable_seed
world=json.loads(Path('data/processed/environment.json').read_text())
p=dict(zip(world['arm_ids'],world['probabilities']))
for pair in [(60,47),(60,37),(60,71)]:
    key='-'.join(map(str,pair))
    for name,kind in [('Random','random'),('Fixed epsilon=0.10','fixed'),
                      ('UCB1','ucb1'),('Thompson Sampling','thompson')]:
        r=simulate([p[i] for i in pair],PolicySpec(name,kind,epsilon=.1),
                   100000,500,stable_seed(20182760,'full:E3:'+key+':'+name))
        print(key,name,r['final']['regret'],r['final']['late_optimal'])
```

Alternate eight-arm sets and synthetic scaling are described in the Q&A, not executed here. Three existing real-data pairs answer the primary question without adding redundant experiments.

## C. Historical CTR uncertainty

**Status:** Wilson intervals, 20,000 bootstrap CTR vectors and a nested 20-by-50 policy comparison were previously implemented and executed, and their saved arithmetic was rechecked now. No additional bootstrap simulations were needed.

Question: how sensitive is the fitted environment, and mean performance, to finite historical click counts? Each arm retains its actual historical sample size. Wilson intervals are listed in the [verification record](presentation_verification.md). For a historical count $c_i$ out of $n_i$,

$$\widetilde c_i^{(b)}\sim\operatorname{Binomial}(n_i,\widehat p_i),\qquad
\widetilde p_i^{(b)}=\widetilde c_i^{(b)}/n_i.$$

For binary observations, this exactly implements an independent within-arm empirical bootstrap with replacement. The selected IDs are held fixed, and the identity of the best arm is recomputed in each refitted world. Real temporal/user dependence and the original arm-selection process are not reconstructed.

Nested budget: 20 outer vectors; for each vector and policy, 50 independent inner runs of 50k rounds. Three policies: fixed epsilon 0.10, UCB1, Thompson. Main E1/E2's 100k-by-500 budget is separate. The two probability layers are not pooled.

Seeds derived with the existing `stable_seed(20182760, label)`:

- `full:E4:outer`: 5915729749857613688.
- `E4:CTR-diagnostic`: 17668581647097425200.
- `full:E4:inner:Fixed epsilon=0.10`: 16978752707326914003.
- `full:E4:inner:UCB1`: 7910805226550056386.
- `full:E4:inner:Thompson Sampling`: 11435221225645421898.

| Policy | Mean over 20 outer-world means | Approx. 95% mean CI | Outer-mean quantiles (5%,50%,95%) |
|---|---:|---|---|
| Fixed epsilon=0.10 | 76.644036 | [71.188300,82.099772] | (60.328832,77.982883,93.631429) |
| UCB1 | 295.998397 | [274.905998,317.090797] | (232.411680,292.073225,389.346910) |
| Thompson Sampling | 60.526059 | [58.637104,62.415015] | (55.246824,59.479084,66.000450) |

The t interval has 19 degrees of freedom and concerns estimation of the mean over the conditional bootstrap-world distribution. It is **not** a 95% population guarantee for real-world regret, nor the range containing 95% of outer worlds. The displayed quantiles are a separate description and are coarse with only 20 outer vectors. Between-world mean variation includes remaining inner Monte Carlo noise. Conditional inner intervals have 49 degrees of freedom. A thousand inner runs are not a thousand independent historical samples.

In the separate 20,000-vector CTR diagnostic, item 60 is best in 99.815% of draws, item 47 in 0.18%, and item 37 in 0.005%; other selected items have zero observed winning frequency. The implementation uses the first argmax in a tie. These are bootstrap frequencies conditional on selection and the empirical binary model, not Bayesian posterior probabilities or proof of the population winner. Thompson's conditional mean is lower than UCB1's in all 20 stored nested worlds; this is a descriptive sensitivity observation, not a universal significance claim.

Limitations: within-arm IID bootstrap, few historical clicks, only 20 nested outer draws, no correction for selecting the arms on the same data, no block/user bootstrap, no formal historical stability test, no live evaluation. Daily historical aggregates exist and could support a later dependence-aware investigation. Exact binomial confidence intervals are not part of the current OBD preprocessing; the archived synthetic concentration study is a different experiment.

## Read-only reproduction and existing-result verification

To reproduce the old experiment *definitions* without exporting files, import `simulate`, `PolicySpec`, and `stable_seed` with bytecode disabled. E3 uses stable labels `full:E3:60-47:UCB1`, etc., as spelled out in the saved seed table, with the pair probabilities from the original vector and budget 100k/500. E4's equivalent standalone reproduction is:

```python
# Run via: PYTHONDONTWRITEBYTECODE=1 python -B  (from repository root)
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,'src')
from mab_project.algorithms import PolicySpec
from mab_project.simulation import simulate, stable_seed
from mab_project.statistics import mc_summary
# Historical counts, preserving item order without a new export.
import pandas as pd
s=pd.read_csv('data/processed/selected_arms.csv')
n=s.impressions.to_numpy(); p=s.ctr.to_numpy()
rng=np.random.default_rng(stable_seed(20182760,'full:E4:outer'))
boot=rng.binomial(n,p,size=(20,len(p)))/n
for name,kind in [('Fixed epsilon=0.10','fixed'),('UCB1','ucb1'),('Thompson Sampling','thompson')]:
    r=simulate(np.repeat(boot,50,axis=0),PolicySpec(name,kind,epsilon=.1),
               50000,1000,stable_seed(20182760,'full:E4:inner:'+name),
               group_size=50,curves=False)
    values=np.array(r['replicate_final']['regret']).reshape(20,50)
    print(name,mc_summary(values.mean(axis=1)))
# Optional diagnostic reproduction; independent from nested policy worlds.
rng=np.random.default_rng(stable_seed(20182760,'E4:CTR-diagnostic'))
draws=rng.binomial(n,p,size=(20000,len(p)))/n
print(np.bincount(np.argmax(draws,axis=1),minlength=len(p))/20000)
```

This snippet is provided for future reproduction and was not needed to rerun E4 during this task. The verification instead recomputed stored means/SD/SE/t endpoints and raw-count regret identities in memory. Existing export runners were not invoked, because they write JSON/CSV files. The full new long-horizon code above was actually executed. No new plots or non-Markdown project files were created.

