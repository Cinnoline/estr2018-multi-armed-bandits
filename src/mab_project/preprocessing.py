"""Column-selective OBD aggregation and validation of the manual arm selection."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .statistics import wilson


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def aggregate_csv(path, chunksize=100000):
    """Read only five columns; aggregate all positions/items, never user features."""
    required = ['item_id', 'position', 'click', 'timestamp', 'propensity_score']
    chunks, days = [], []
    rows, psmin, psmax, start, end = 0, np.inf, -np.inf, None, None
    for frame in pd.read_csv(path, usecols=required, chunksize=chunksize):
        if frame[required].isna().any().any():
            raise ValueError("Missing required data; no silent row filtering")
        if not frame['click'].isin([0, 1]).all():
            raise ValueError("click must be binary")
        if not ((frame['propensity_score'] > 0) & (frame['propensity_score'] <= 1)).all():
            raise ValueError("Invalid propensity score")
        chunks.append(frame.groupby(['position', 'item_id'])['click'].agg(impressions='count', clicks='sum'))
        frame['day'] = frame['timestamp'].str[:10]
        days.append(frame.groupby(['position', 'item_id', 'day'])['click'].agg(impressions='count', clicks='sum'))
        rows += len(frame)
        psmin = min(psmin, float(frame.propensity_score.min()))
        psmax = max(psmax, float(frame.propensity_score.max()))
        lo, hi = frame.timestamp.min(), frame.timestamp.max()
        start, end = min(start or lo, lo), max(end or hi, hi)
    if not chunks:
        raise ValueError("CSV is empty")
    items = pd.concat(chunks).groupby(level=[0, 1]).sum().reset_index()
    items['ctr'] = items.clicks / items.impressions
    positions = items.groupby('position')[['impressions', 'clicks']].sum().reset_index()
    positions['ctr'] = positions.clicks / positions.impressions
    daily = pd.concat(days).groupby(level=[0, 1, 2]).sum().reset_index()
    daily['ctr'] = daily.clicks / daily.impressions
    meta = {'rows': rows, 'timestamp_min': start, 'timestamp_max': end,
            'propensity_min': psmin, 'propensity_max': psmax,
            'used_columns': required, 'dropped_rows': 0}
    return items, positions, daily, meta


def reconstruct_selection(items, config):
    eligible = items[(items.position == config['position']) &
                     (items.impressions >= config['minimum_impressions']) &
                     (items.clicks >= config['minimum_clicks'])].set_index('item_id').sort_index()
    targets = eligible.ctr.quantile(config['quantiles'])
    selected = []
    for target in targets:
        candidates = eligible.loc[~eligible.index.isin(selected)]
        if candidates.empty:
            raise ValueError("Not enough eligible arms")
        selected.append(int((candidates.ctr-target).abs().idxmin()))
    return eligible.loc[selected].sort_values('ctr').index.tolist()


def selected_statistics(items, config, validate=True):
    selected_ids = config['selected_arms']
    pool = items[items.position == config['position']].set_index('item_id')
    if not set(selected_ids).issubset(pool.index):
        raise ValueError("Selected arms missing at chosen raw position")
    selected = pool.loc[selected_ids].reset_index().copy()
    selected['ctr_low'], selected['ctr_high'] = wilson(selected.clicks.to_numpy(), selected.impressions.to_numpy())
    selected['bernoulli_variance'] = selected.ctr * (1-selected.ctr)
    selected['estimated_se'] = np.sqrt(selected.bernoulli_variance / selected.impressions)
    selected['relative_se'] = selected.estimated_se / selected.ctr.replace(0, np.nan)
    selected['gap'] = selected.ctr.max() - selected.ctr
    selected['rank'] = selected.ctr.rank(method='min', ascending=False).astype(int)
    if validate:
        reconstructed = reconstruct_selection(items, config)
        if reconstructed != selected_ids:
            raise ValueError(f"Quantile selection mismatch: {reconstructed}")
        actual = selected[['item_id','impressions','clicks']].astype(int).values.tolist()
        if actual != config['reference_counts']:
            raise ValueError(f"Checkpoint counts mismatch: {actual}; inspect file/policy/campaign/position")
        np.testing.assert_allclose(selected.ctr, config['reference_ctrs'], rtol=0,
                                   atol=config['ctr_rounding_tolerance'])
    return selected


def preprocess(input_path, output_dir, selection_path, chunksize=100000):
    config = json.loads(Path(selection_path).read_text())
    items, positions, daily, meta = aggregate_csv(input_path, chunksize)
    selected = selected_statistics(items, config)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    items.to_csv(output/'item_statistics.csv', index=False)
    positions.to_csv(output/'position_statistics.csv', index=False)
    selected.to_csv(output/'selected_arms.csv', index=False)
    daily[(daily.position == config['position']) & daily.item_id.isin(config['selected_arms'])].to_csv(output/'selected_daily.csv', index=False)
    probabilities = selected.ctr.to_list()
    sorted_p = sorted(probabilities)
    meta.update({'dataset': config['dataset'], 'campaign': config['campaign'],
                 'logging_policy_declared_by_user': config['logging_policy'],
                 'logging_policy_verification': 'CSV has no policy label; uniform 0.0125 propensities and reference counts checked',
                 'raw_path': str(Path(input_path).resolve()), 'raw_sha256': sha256(input_path),
                 'raw_bytes': Path(input_path).stat().st_size, 'position': config['position'],
                 'selection': config, 'selection_validated': True,
                 'selected_impressions': int(selected.impressions.sum()),
                 'selected_clicks': int(selected.clicks.sum()), 'arm_ids': config['selected_arms'],
                 'probabilities': probabilities, 'best_arm': int(selected.loc[selected.ctr.idxmax(),'item_id']),
                 'best_arm_gap': sorted_p[-1]-sorted_p[-2],
                 'environment_type': 'stationary real-data-calibrated Bernoulli simulation',
                 'post_selection_adjustment': False})
    if not (np.isclose(meta['propensity_min'], 0.0125) and np.isclose(meta['propensity_max'], 0.0125)):
        raise ValueError("Propensities inconsistent with the specified random source")
    (output/'environment.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(selected[['item_id','impressions','clicks','ctr','ctr_low','ctr_high','gap','rank']].to_string(index=False))
    print(f"Validated position {config['position']}, {meta['selected_impressions']} selected impressions, best item {meta['best_arm']}, gap {meta['best_arm_gap']:.10f}")
    return meta
