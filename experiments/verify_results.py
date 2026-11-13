"""Verify saved metrics and replay representative final simulations exactly."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mab_project.algorithms import PolicySpec
from mab_project.simulation import simulate

data = json.loads((ROOT / 'results/final/experiments.json').read_text())
checked = 0
for section in ['main', 'gap', 'arms', 'sensitivity']:
    groups = [data[section]] if section in ['main', 'sensitivity'] else data[section].values()
    for group in groups:
        for r in group.values():
            counts = np.array(r['replicate_final']['counts'])
            regret = np.array(r['replicate_final']['regret'])
            means = np.array(r['means'])
            np.testing.assert_array_equal(counts.sum(axis=1), r['horizon'])
            np.testing.assert_allclose(regret, counts @ (means.max() - means), atol=1e-8)
            f = r['final']['regret']; M = r['replications']
            np.testing.assert_allclose(f['mean'], regret.mean())
            np.testing.assert_allclose(f['sd'], regret.std(ddof=1))
            np.testing.assert_allclose(f['se'], regret.std(ddof=1) / np.sqrt(M))
            np.testing.assert_allclose(f['high'] - f['mean'], t.ppf(.975, M-1) * f['se'])
            assert all(np.isfinite(regret)) and all(regret >= 0)
            checked += 1
print('Verified saved count identities and Monte Carlo intervals:', checked, 'configurations')

for name in ['UCB1', 'Thompson Sampling', 'Decreasing epsilon (c=10)']:
    r = data['main'][name]
    replay = simulate(r['means'], PolicySpec(**r['spec']), r['horizon'], r['replications'], r['seed'])
    assert r == replay, f'Replay differs for {name}; check dependency versions.'
    print('Exact final-run replay passed:', name, flush=True)

# Also check reported rounded numbers and every CSV row against source results.
with (ROOT / 'results/final/summary.csv').open() as stream:
    for row in csv.DictReader(stream):
        group = data[row['experiment']]
        if row['experiment'] in ['gap', 'arms']:
            group = group[row['instance']]
        np.testing.assert_allclose(float(row['regret']), group[row['algorithm']]['final']['regret']['mean'])
text = (ROOT / 'report/report.md').read_text()
for name in data['main']:
    assert f"{data['main'][name]['final']['regret']['mean']:.2f}" in text
assert all(r['exact'] <= r['hoeffding'] + 1e-12 for r in data['concentration'])
print('CSV, report main numbers, and exact binomial upper-bound checks passed.')
