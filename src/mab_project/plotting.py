"""Shared experimental figures, E5 c-UCB visuals, and compact report PDFs."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

COLORS = {
    'Random': '#7f8c8d',
    'Fixed epsilon=0.10': '#d55e00',
    'UCB1': '#0072b2',
    'Thompson Sampling': '#009e73',
    'Decreasing c=100': '#8b5da7',
    'c-UCB (c=0.05)': '#18344b',
    'c-UCB (c=0.10)': '#56b4e9',
}
SHORT = {
    'Random': 'Random',
    'Fixed epsilon=0.10': r'$\epsilon$-greedy (0.10)',
    'UCB1': r'UCB1 ($c=\sqrt{2}$)',
    'Thompson Sampling': 'Thompson sampling',
    'Decreasing c=100': r'Decreasing $\epsilon$ ($c=100$)',
    'c-UCB (c=0.05)': r'$c$-UCB ($c=0.05$)',
    'c-UCB (c=0.10)': r'$c$-UCB ($c=0.10$)',
}


def _k_fmt(x, _):
    if x == 0:
        return '0'
    if abs(x) >= 1_000_000:
        return f'{x/1_000_000:g}M'
    if abs(x) >= 1000:
        return f'{x/1000:g}k'
    return f'{x:g}'


def _c_tick_label(c):
    if math.isclose(c, math.sqrt(2.0), rel_tol=1e-6):
        return r'$\sqrt{2}$'
    return f'{c:g}'


def style(font_size=10.5):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': font_size,
        'axes.titlesize': font_size + 0.5,
        'axes.titleweight': 'bold',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.18,
        'axes.axisbelow': True,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })


def save(fig, output, name, extensions=('pdf', 'png', 'svg')):
    Path(output).mkdir(parents=True, exist_ok=True)
    for extension in extensions:
        fig.savefig(Path(output) / f'{name}.{extension}', bbox_inches='tight', dpi=200)
    plt.close(fig)


def line(ax, r, metric, name, color=None, start=1, label=None, ls='-', lw=2.0, alpha_band=0.16):
    s = r['curves'][metric]
    x = np.array(r['rounds'])
    mask = x >= start
    color = color or COLORS.get(name, '#8b5da7')
    lbl = label if label is not None else SHORT.get(name, name)
    ax.plot(x[mask], np.array(s['mean'])[mask], label=lbl, color=color, lw=lw, ls=ls)
    ax.fill_between(x[mask], np.array(s['low'])[mask], np.array(s['high'])[mask],
                    color=color, alpha=alpha_band, lw=0)


def dataset_figures(processed, output):
    style(10.5)
    d = pd.read_csv(Path(processed) / 'selected_arms.csv')
    x = np.arange(len(d))
    colors = ['#18344b' if r == 1 else '#007f86' for r in d['rank']]

    # 1. Empirical CTR with 95% Wilson CIs
    fig, ax = plt.subplots(figsize=(6.8, 3.9), layout='constrained')
    for i, row in d.iterrows():
        c = '#18344b' if row['rank'] == 1 else '#007f86'
        yerr = [[100 * (row['ctr'] - row['ctr_low'])], [100 * (row['ctr_high'] - row['ctr'])]]
        ax.errorbar(i, 100 * row['ctr'], yerr=yerr, fmt='o', color=c, capsize=4, lw=1.8, ms=6)
        ax.text(i, 100 * row['ctr_high'] + 0.04, f"{100*row['ctr']:.2f}%",
                ha='center', va='bottom', fontsize=8.5, color=c,
                fontweight='bold' if row['rank'] == 1 else 'normal')
    # Draw subtle horizontal guides from item 47 and item 60 to x=6.5 to highlight Δ_min
    p47, p60 = 100 * d['ctr'].iloc[-2], 100 * d['ctr'].iloc[-1]
    ax.plot([6.0, 6.55], [p47, p47], ls=':', color='#18344b', lw=0.9, alpha=0.7)
    ax.plot([6.45, 7.0], [p60, p60], ls=':', color='#18344b', lw=0.9, alpha=0.7)
    ax.annotate('', xy=(6.5, p60), xytext=(6.5, p47),
                arrowprops=dict(arrowstyle='<->', color='#18344b', lw=1.1))
    ax.annotate(
        r'Top gap $\Delta_{\min}=0.474$ pp' + '\n(Item 60 vs. Item 47)',
        xy=(6.46, 0.82), xytext=(3.4, 1.18),
        fontsize=8.8, color='#18344b',
        bbox=dict(boxstyle='round,pad=0.3', fc='#f4f8fa', ec='#18344b', lw=0.8),
        arrowprops=dict(arrowstyle='->', color='#18344b', lw=1.0),
    )
    ax.set(xticks=x, xticklabels=[f"{int(r.item_id)}*" if r['rank'] == 1 else str(int(r.item_id)) for _, r in d.iterrows()],
           xlabel='Selected OBD item ID (position 2; * denotes best fitted arm)',
           ylabel='Empirical CTR (%)', ylim=(0, 1.55),
           title='Selected OBD Arms: Empirical CTR with Marginal 95% Wilson CIs')
    save(fig, output, 'ctr_wilson')

    # 2. Historical impressions and clicks
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), layout='constrained')
    axs[0].bar(x, d['impressions'], color='#0072b2', width=0.68)
    for i, v in enumerate(d['impressions']):
        axs[0].text(i, v + 120, f'{int(v):,}', ha='center', va='bottom', fontsize=8)
    axs[0].set(xticks=x, xticklabels=d.item_id, xlabel='Item ID', ylabel='Historical impressions',
               ylim=(0, 7100), title='(a) Impressions per Arm (Total: 45,505)')

    axs[1].bar(x, d['clicks'], color=['#18344b' if r == 1 else '#d55e00' for r in d['rank']], width=0.68)
    for i, v in enumerate(d['clicks']):
        axs[1].text(i, v + 1.2, f'{int(v)}', ha='center', va='bottom', fontsize=8.5,
                    fontweight='bold' if d['rank'].iloc[i] == 1 else 'normal')
    axs[1].set(xticks=x, xticklabels=d.item_id, xlabel='Item ID', ylabel='Historical clicks',
               ylim=(0, 68), title='(b) Observed Clicks per Arm (Total: 176)')
    save(fig, output, 'historical_counts')

    # 3. Relative SE
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout='constrained')
    ax.bar(x, 100 * d.relative_se, color=colors, width=0.68)
    for i, v in enumerate(100 * d.relative_se):
        ax.text(i, v + 1.0, f'{v:.1f}%', ha='center', va='bottom', fontsize=8.5)
    ax.set(xticks=x, xticklabels=d.item_id, xlabel='Item ID (ascending empirical CTR)',
           ylabel=r'Relative standard error $\mathrm{SE}/\widehat{p}_i$ (%)', ylim=(0, 52),
           title='Relative Precision of Historical CTR Estimates')
    save(fig, output, 'ctr_precision')


def _plot_allocation_heatmap(ax, records_list, labels, ids, probs, title=None, fontsize_cell=8.5):
    allocation = np.array([r['final']['allocation']['mean'] for r in records_list])
    im = ax.imshow(allocation, aspect='auto', vmin=0, vmax=1, cmap='YlGnBu')
    for i in range(len(records_list)):
        for j in range(len(ids)):
            val = allocation[i, j]
            ax.text(j, i, f'{100*val:.1f}%', ha='center', va='center', fontsize=fontsize_cell,
                    color='white' if val > 0.50 else '#18344b',
                    fontweight='bold' if (j == len(ids) - 1 and val > 0.50) else 'normal')
    xlabels = [f'{arm}*\n({100*p:.2f}%)' if j == len(ids) - 1 else f'{arm}\n({100*p:.2f}%)'
               for j, (arm, p) in enumerate(zip(ids, probs))]
    ax.set(xticks=np.arange(len(ids)), xticklabels=xlabels,
           yticks=np.arange(len(labels)), yticklabels=labels,
           xlabel='OBD item ID (fitted CTR; * = best arm)')
    if title:
        ax.set_title(title)
    ax.grid(False)
    return im


def experiment_figures(root, profile='full'):
    style(10.5)
    root = Path(root)
    output = root / 'results/figures' / profile
    base = root / 'results/data' / profile
    read = lambda e: json.loads((base / f'{e}.json').read_text()) if (base / f'{e}.json').exists() else None
    e1, e2, e3, e4, e5, e1_long = [read(e) for e in ['E1', 'E2', 'E3', 'E4', 'E5', 'E1_long']]

    if e1:
        main = e1['records']['eight_obd_arms']
        ids = e1['metadata']['environment']['arm_ids']
        probs = e1['metadata']['environment']['probabilities']
        runs = next(iter(main.values()))['runs']
        horizon = next(iter(main.values()))['horizon']
        order_e1 = ['Random', 'UCB1', 'Fixed epsilon=0.10', 'Decreasing c=100', 'Thompson Sampling']
        present_e1 = [n for n in order_e1 if n in main]

        # E1a: Main regret
        fig, ax = plt.subplots(figsize=(6.8, 3.9), layout='constrained')
        for name in present_e1:
            r = main[name]
            ls = '--' if name in {'Random', 'Decreasing c=100'} else '-'
            lw = 1.9 if ls == '--' else 2.2
            lbl = f"{SHORT[name]} ({r['final']['regret']['mean']:.1f})"
            line(ax, r, 'regret', name, label=lbl, ls=ls, lw=lw)
        ax.set(xlabel='Simulated round $t$', ylabel='Mean cumulative pseudo-regret $R_t$',
               ylim=(0, None), xlim=(0, horizon),
               title=f'E1: Cumulative Pseudo-Regret on 8 OBD Arms ($M={runs}$, 95% $t$-CIs)')
        ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
        ax.legend(fontsize=8.8, loc='upper left', frameon=True, facecolor='white', framealpha=0.92)
        save(fig, output, 'main_regret')

        # E1b: Main learning (average reward & disjoint-window optimal selection)
        core = [n for n in ['Random', 'UCB1', 'Fixed epsilon=0.10', 'Thompson Sampling'] if n in main]
        fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), layout='constrained')
        best_p = max(probs)
        for name in core:
            r = main[name]
            ls = '--' if name == 'Random' else '-'
            line(axs[0], r, 'average_reward', name, start=max(1, horizon // 100), ls=ls)
            w = r['windows']
            xx = [v['round'] for v in w]
            s = [v['optimal_probability'] for v in w]
            axs[1].plot(xx, [v['mean'] for v in s], color=COLORS[name], label=SHORT[name], lw=2.0, ls=ls)
            axs[1].fill_between(xx, [v['low'] for v in s], [v['high'] for v in s],
                                color=COLORS[name], alpha=0.15, lw=0)
        axs[0].axhline(best_p, ls=':', color='#18344b', lw=1.2)
        axs[0].text(horizon * 0.03, best_p - 0.00045, f'Best fitted CTR: {100*best_p:.3f}% (Item 60)',
                    fontsize=8.5, color='#18344b')
        axs[0].set(xlabel='Simulated round $t$', ylabel='Average observed reward through round $t$',
                   title='(a) Cumulative Average Observed Reward')
        axs[0].yaxis.set_major_formatter(PercentFormatter(1))
        axs[1].axhline(0.9125, ls=':', color='#d55e00', lw=1.1, alpha=0.8)
        axs[1].text(horizon * 0.52, 0.855, r'$\epsilon=0.10$ ceiling ($91.25\%$)',
                    fontsize=8.2, color='#d55e00')
        axs[1].axhline(0.125, ls=':', color='#7f8c8d', lw=1.0, alpha=0.8)
        axs[1].set(xlabel='Round at end of disjoint window', ylabel='Window-averaged optimal selection',
                   ylim=(0, 1.03), title='(b) Disjoint-Window Optimal-Arm Selection')
        for ax in axs:
            ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
            ax.legend(fontsize=8.5, loc='center right', frameon=True, facecolor='white', framealpha=0.9)
        save(fig, output, 'main_learning')

        # E1c: Arm allocation heatmap (all 5 E1 policies)
        fig, ax = plt.subplots(figsize=(7.6, 3.8), layout='constrained')
        im = _plot_allocation_heatmap(
            ax, [main[n] for n in present_e1], [SHORT[n] for n in present_e1], ids, probs,
            title=f'E1: Mean Arm-Selection Allocation Across {horizon:,} Rounds ($M={runs}$)'
        )
        fig.colorbar(im, ax=ax, label='Fraction of selections', shrink=0.86)
        save(fig, output, 'arm_allocation')

    if e2:
        policies = e2['records']['eight_obd_arms']
        horizon = next(iter(policies.values()))['horizon']
        runs = next(iter(policies.values()))['runs']

        # E2a: Fixed epsilon sensitivity
        fixed = sorted(
            [(n, r) for n, r in policies.items() if r['spec']['kind'] == 'fixed'],
            key=lambda kv: kv[1]['spec']['epsilon'],
        )
        eps_colors = ['#6a3d9a', '#1f78b4', '#009e73', '#d55e00', '#b15928']
        fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), layout='constrained')
        for j, (name, r) in enumerate(fixed):
            eps = r['spec']['epsilon']
            color = eps_colors[j % len(eps_colors)]
            tag = r'$\epsilon=0.00$ (greedy)' if eps == 0 else rf'$\epsilon={eps:.2f}$'
            lbl_a = f"{tag} ({r['final']['regret']['mean']:.1f})"
            line(axs[0], r, 'regret', name, color=color, label=lbl_a)
            w = r['windows']
            axs[1].plot([v['round'] for v in w], [v['optimal_probability']['mean'] for v in w],
                        label=tag, color=color, lw=2.0)
        axs[0].set(xlabel='Simulated round $t$', ylabel='Mean cumulative pseudo-regret',
                   xlim=(0, horizon), ylim=(0, None),
                   title=f'(a) Fixed-$\\epsilon$ Regret ($M={runs}$, 95% $t$-CIs)')
        axs[1].set(xlabel='Round at end of disjoint window', ylabel='Window-averaged optimal selection',
                   xlim=(0, horizon), ylim=(0, 1.03),
                   title='(b) Disjoint-Window Optimal Selection')
        axs[0].legend(fontsize=8.4, loc='upper left', frameon=True, facecolor='white', framealpha=0.92)
        axs[1].legend(fontsize=8.4, loc='lower right', frameon=True, facecolor='white', framealpha=0.92)
        for ax in axs:
            ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
        save(fig, output, 'epsilon_sensitivity')

        # E2b: Decreasing epsilon sensitivity (upgraded to 2 panels)
        dec = sorted(
            [(n, r) for n, r in policies.items() if r['spec']['kind'] == 'decreasing'],
            key=lambda kv: kv[1]['spec']['decay_c'],
        )
        dec_colors = ['#5e3c99', '#c51b7d', '#e66101']
        fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), layout='constrained')
        for j, (name, r) in enumerate(dec):
            c_val = r['spec']['decay_c']
            color = dec_colors[j % len(dec_colors)]
            mean_r = r['final']['regret']['mean']
            sd_r = r['final']['regret']['sd']
            med_r = r['final']['regret_quantiles'][2]
            lbl = rf'$c={c_val:g}$ (mean {mean_r:.1f}, med {med_r:.1f}, SD {sd_r:.1f})'
            line(axs[0], r, 'regret', name, color=color, label=lbl)
            w = r['windows']
            axs[1].plot([v['round'] for v in w], [v['optimal_probability']['mean'] for v in w],
                        label=rf'Decreasing $c={c_val:g}$', color=color, lw=2.0)
        axs[0].set(xlabel='Simulated round $t$', ylabel='Mean cumulative pseudo-regret',
                   xlim=(0, horizon), ylim=(0, None),
                   title=r'(a) Decreasing $\epsilon_t=\min(1,cK/t)$ Regret (95% $t$-CIs)')
        axs[1].set(xlabel='Round at end of disjoint window', ylabel='Window-averaged optimal selection',
                   xlim=(0, horizon), ylim=(0, 1.03),
                   title='(b) Disjoint-Window Optimal Selection')
        axs[0].legend(fontsize=8.0, loc='upper left', frameon=True, facecolor='white', framealpha=0.92)
        axs[1].legend(fontsize=8.5, loc='lower right', frameon=True, facecolor='white', framealpha=0.92)
        for ax in axs:
            ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
        save(fig, output, 'decreasing_sensitivity')

    if e3:
        keys = list(e3['records'])
        runs = next(iter(next(iter(e3['records'].values())).values()))['runs']
        horizon = next(iter(next(iter(e3['records'].values())).values()))['horizon']
        gap_vals = []
        for k in keys:
            r0 = next(iter(e3['records'][k].values()))
            gap_vals.append(100.0 * abs(r0['probabilities'][0] - r0['probabilities'][1]))
        # Pair labels in percentage points with explicit (arm1, arm2) tuple notation
        pair_labels = [f"{g:.2f}\n({k.replace('-', ', ')})" for g, k in zip(gap_vals, keys)]
        policy_order = ['Random', 'UCB1', 'Fixed epsilon=0.10', 'c-UCB (c=0.10)', 'Thompson Sampling', 'c-UCB (c=0.05)']
        present_e3 = [n for n in policy_order if n in next(iter(e3['records'].values()))]

        fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.45), layout='constrained')
        for name in present_e3:
            rs = [e3['records'][k][name] for k in keys]
            ls = '--' if name == 'Random' else '-'
            lw = 2.2 if name == 'c-UCB (c=0.05)' else 1.9
            ms = 5.5 if name in {'c-UCB (c=0.05)', 'c-UCB (c=0.10)'} else 5.8
            # Panel (a): final regret
            yy = [r['final']['regret']['mean'] for r in rs]
            err = [r['final']['regret']['high'] - r['final']['regret']['mean'] for r in rs]
            axs[0].errorbar(gap_vals, yy, yerr=err, label=SHORT[name], color=COLORS[name],
                            marker='o', ms=ms, lw=lw, ls=ls, capsize=3.2)
            # Panel (b): final 10% optimal selection
            yy_o = [r['final']['late_optimal']['mean'] for r in rs]
            err_o = [r['final']['late_optimal']['high'] - r['final']['late_optimal']['mean'] for r in rs]
            axs[1].errorbar(gap_vals, yy_o, yerr=err_o, label=SHORT[name], color=COLORS[name],
                            marker='o', ms=ms, lw=lw, ls=ls, capsize=3.2)
            # Panel (c): suboptimal pulls with 95% MC error bars
            sub_arrs = [np.array(r['replicate_final']['counts'])[:, 1] for r in rs]
            sub_m = [a.mean() for a in sub_arrs]
            from scipy.stats import t as tdist
            sub_err = [float(tdist.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))) for a in sub_arrs]
            axs[2].errorbar(gap_vals, sub_m, yerr=sub_err, label=SHORT[name], color=COLORS[name],
                            marker='o', ms=ms, lw=lw, ls=ls, capsize=3.2)

        if profile == 'full' and 'UCB1' in present_e3:
            axs[0].annotate('UCB1 regret rises\n186 → 285 (higher $\\Delta$)',
                            xy=(gap_vals[-1], 285), xytext=(0.60, 155),
                            fontsize=8.2, color='#0072b2',
                            bbox=dict(boxstyle='round,pad=0.25', fc='#f0f7fb', ec='#0072b2', lw=0.7),
                            arrowprops=dict(arrowstyle='->', color='#0072b2', lw=0.9))
            axs[1].axhline(0.95, ls=':', color='#d55e00', lw=1.0, alpha=0.75)
            axs[1].text(0.65, 0.895, r'$\epsilon=0.10$ ceiling ($0.95$)', fontsize=8.0, color='#d55e00')
            axs[2].annotate('UCB1 errors drop\n39.3k → 30.3k',
                            xy=(gap_vals[-1], 30251), xytext=(0.58, 20000),
                            fontsize=8.2, color='#0072b2',
                            bbox=dict(boxstyle='round,pad=0.25', fc='#f0f7fb', ec='#0072b2', lw=0.7),
                            arrowprops=dict(arrowstyle='->', color='#0072b2', lw=0.9))

        for ax in axs:
            ax.set_xticks(gap_vals)
            ax.set_xticklabels(pair_labels, fontsize=8.5)
            ax.set_xlim(min(gap_vals) - 0.05, max(gap_vals) + 0.06)
            ax.set_xlabel(r'Empirical CTR gap $\Delta$ (pp; OBD item pair)')
        axs[0].set(ylabel='Final mean cumulative pseudo-regret', ylim=(0, None),
                   title=r'(a) Cumulative Regret ($R_T=\Delta\cdot N_{\mathrm{sub}}$)')
        axs[1].set(ylabel='Optimal fraction in final 10%', ylim=(0, 1.04),
                   title='(b) Late Optimal-Arm Identification')
        axs[2].set(ylabel=r'Mean suboptimal pulls $N_{\mathrm{sub}}(T)$', ylim=(0, None),
                   title='(c) Suboptimal Arm Selections')
        axs[2].yaxis.set_major_formatter(FuncFormatter(_k_fmt))

        handles, lbls = axs[0].get_legend_handles_labels()
        ncol = 3 if len(present_e3) > 4 else len(present_e3)
        fig.legend(handles, lbls, loc='upper center', bbox_to_anchor=(0.5, 1.16),
                   ncol=ncol, frameon=True, facecolor='white', fontsize=9.2)
        fig.suptitle(f'E3: Two-Arm Reward-Gap Sensitivity on Actual OBD Item Pairs ($T={horizon:,}$, $M={runs}$)',
                     y=1.23, fontsize=11.5, fontweight='bold')
        save(fig, output, 'gap_sensitivity')

    if e4:
        fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.1), layout='constrained',
                                gridspec_kw={'width_ratios': [0.95, 1.15]})
        x = np.arange(len(e4['arm_ids']))
        freqs = e4['bootstrap_best_arm_frequency']
        bar_cols = ['#18344b' if i == len(x) - 1 else '#007f86' for i in range(len(x))]
        axs[0].bar(x, freqs, color=bar_cols, width=0.68)
        for i, f in enumerate(freqs):
            if f > 0:
                txt = f'{100*f:.3f}%' if f < 0.001 or f > 0.99 else f'{100*f:.2f}%'
                axs[0].text(i, f + 0.02, txt, ha='center', va='bottom',
                            fontsize=8.6 if i == len(x) - 1 else 7.8,
                            fontweight='bold' if i == len(x) - 1 else 'normal')
        axs[0].set(xticks=x, xticklabels=e4['arm_ids'], xlabel='Selected OBD item ID',
                   ylabel='Bootstrap best-arm frequency', ylim=(0, 1.12),
                   title=f"(a) Best-Arm Stability ({e4['diagnostic_outer_draws']:,} Bootstrap Draws)")

        e4_order = [n for n in ['UCB1', 'Fixed epsilon=0.10', 'c-UCB (c=0.10)', 'Thompson Sampling', 'c-UCB (c=0.05)']
                    if n in e4['policies']]
        for n in e4['policies']:
            if n not in e4_order:
                e4_order.append(n)
        tick_map = {
            'UCB1': 'UCB1\n' + r'($c=\sqrt{2}$)',
            'Fixed epsilon=0.10': r'$\epsilon$-greedy' + '\n(0.10)',
            'c-UCB (c=0.10)': r'$c$-UCB' + '\n(0.10)',
            'Thompson Sampling': 'Thompson\nsampling',
            'c-UCB (c=0.05)': r'$c$-UCB' + '\n(0.05)',
        }
        vals = [e4['policies'][n]['outer_mean_regret'] for n in e4_order]
        bp = axs[1].boxplot(vals, tick_labels=[tick_map.get(n, n) for n in e4_order], showmeans=True,
                            widths=0.46, patch_artist=True,
                            boxprops=dict(facecolor='#eef5f9', edgecolor='#18344b', lw=1.1),
                            medianprops=dict(color='#d55e00', lw=1.8),
                            meanprops=dict(marker='^', markerfacecolor='#009e73', markeredgecolor='#18344b', ms=6.5))
        rng_j = np.random.default_rng(0)
        for idx, v in enumerate(vals, start=1):
            jitter = rng_j.uniform(-0.08, 0.08, size=len(v))
            axs[1].scatter(np.full(len(v), idx) + jitter, v, s=15, alpha=0.55, color='#18344b', zorder=3)
        lines_box = []
        frac = e4.get('fraction_outer_thompson_lower_mean', None)
        if frac is not None:
            lines_box.append(f"TS < UCB1: {int(round(frac * e4['outer']))}/{e4['outer']} worlds")
        frac_c = e4.get('fraction_outer_cucb005_lower_than_thompson', None)
        if frac_c is not None:
            lines_box.append(f"$c$-UCB (0.05) < TS: {int(round(frac_c * e4['outer']))}/{e4['outer']} worlds")
        if lines_box:
            lines_box.append('(orange = median, ▲ = mean)')
            axs[1].text(0.97, 0.94, '\n'.join(lines_box),
                        transform=axs[1].transAxes, ha='right', va='top', fontsize=8.2,
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#b0c4d4', alpha=0.95))
        axs[1].set(ylabel='Conditional mean regret per outer world',
                   title=f"(b) Nested Bootstrap ({e4['outer']} Worlds × {e4['inner']} Runs, $T={e4['horizon']//1000}k$)")
        axs[1].tick_params(axis='x', labelsize=8.6)
        save(fig, output, 'ctr_bootstrap_sensitivity')

    if e5:
        c_recs = sorted(
            e5['records']['eight_obd_arms'].values(),
            key=lambda r: r['spec']['ucb_c'],
        )
        cs = [r['spec']['ucb_c'] for r in c_recs]
        means = [r['final']['regret']['mean'] for r in c_recs]
        errs = [r['final']['regret']['high'] - r['final']['regret']['mean'] for r in c_recs]
        meds = [r['final']['regret_quantiles'][2] for r in c_recs]
        runs = c_recs[0]['runs']
        horizon = c_recs[0]['horizon']

        # E5a: Two-panel sensitivity + cross-method learning curves
        fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.1), layout='constrained')
        axs[0].errorbar(cs, means, yerr=errs, color='#0072b2', marker='o', ms=6, lw=2.1, capsize=3.5,
                        label=r'$c$-UCB mean ($\pm$95% $t$-CI)')
        axs[0].plot(cs, meds, color='#009e73', marker='s', ms=5, lw=1.8, ls='--',
                    label=r'$c$-UCB median')
        if e1:
            e1m = e1['records']['eight_obd_arms']
            ts_m = e1m['Thompson Sampling']['final']['regret']['mean']
            eg_m = e1m['Fixed epsilon=0.10']['final']['regret']['mean']
            axs[0].axhline(ts_m, color='#009e73', ls=':', lw=1.4, label=f'Thompson Sampling ({ts_m:.1f})')
            axs[0].axhline(eg_m, color='#d55e00', ls='-.', lw=1.3, label=rf'$\epsilon$-greedy 0.10 ({eg_m:.1f})')
        axs[0].axvspan(0.008, 0.035, color='#d55e00', alpha=0.07)
        axs[0].text(0.017, max(means) * 0.89, 'Under-exploration\nlock-in (high SD)',
                    ha='center', fontsize=8.0, color='#a64400')
        axs[0].set_xscale('log')
        axs[0].set_xticks(cs)
        axs[0].set_xticklabels([_c_tick_label(c) for c in cs], fontsize=8.5)
        from matplotlib.transforms import ScaledTranslation
        xl = axs[0].get_xticklabels()
        xl[1].set_transform(xl[1].get_transform() + ScaledTranslation(-2.5 / 72, 0, fig.dpi_scale_trans))
        xl[2].set_transform(xl[2].get_transform() + ScaledTranslation(2.5 / 72, 0, fig.dpi_scale_trans))
        axs[0].set(xlabel=r'Exploration coefficient $c$ (log scale; $c=\sqrt{2}$ is canonical UCB1)',
                   ylabel='Final cumulative pseudo-regret', ylim=(0, 645),
                   title=f'(a) $c$-UCB Regret Sensitivity ($T={horizon//1000}k$, $M={runs}$)')
        axs[0].legend(fontsize=8.0, loc='upper center', bbox_to_anchor=(0.49, 0.98),
                      frameon=True, facecolor='white', framealpha=0.94)

        # Panel (b): Learning curves comparing good c-UCB against E1 baselines
        c_by_name = e5['records']['eight_obd_arms']
        if e1:
            e1m = e1['records']['eight_obd_arms']
            compare_items = [
                ('Random', e1m['Random'], '--', 1.7),
                ('UCB1', e1m['UCB1'], '-', 2.1),
                ('Fixed epsilon=0.10', e1m['Fixed epsilon=0.10'], '-', 2.0),
                ('c-UCB (c=0.10)', c_by_name['c-UCB (c=0.10)'], '-', 2.0),
                ('Decreasing c=100', e1m['Decreasing c=100'], '--', 1.8),
                ('Thompson Sampling', e1m['Thompson Sampling'], '-', 2.1),
                ('c-UCB (c=0.05)', c_by_name['c-UCB (c=0.05)'], '-', 2.4),
            ]
            for name, rec, ls, lw in compare_items:
                lbl = f"{SHORT[name]} ({rec['final']['regret']['mean']:.1f})"
                line(axs[1], rec, 'regret', name, label=lbl, ls=ls, lw=lw)
        else:
            for rec in c_recs:
                line(axs[1], rec, 'regret', rec['spec']['name'], label=rec['spec']['name'])
        axs[1].set(xlabel='Simulated round $t$', ylabel='Mean cumulative pseudo-regret $R_t$',
                   xlim=(0, horizon), ylim=(0, None),
                   title='(b) Tuned $c$-UCB vs. Baseline Methods (95% $t$-CIs)')
        axs[1].xaxis.set_major_formatter(FuncFormatter(_k_fmt))
        axs[1].legend(fontsize=7.9, loc='upper left', frameon=True, facecolor='white', framealpha=0.92)
        save(fig, output, 'ucb_c_sensitivity')

        # E5b: Windowed optimal selection + combined allocation heatmap
        if e1:
            e1m = e1['records']['eight_obd_arms']
            ids = e1['metadata']['environment']['arm_ids']
            probs = e1['metadata']['environment']['probabilities']
            fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.1), layout='constrained',
                                    gridspec_kw={'width_ratios': [1.0, 1.25]})
            opt_items = [
                ('c-UCB (c=0.05)', c_by_name['c-UCB (c=0.05)'], '-', 2.3),
                ('Thompson Sampling', e1m['Thompson Sampling'], '-', 2.1),
                ('c-UCB (c=0.10)', c_by_name['c-UCB (c=0.10)'], '-', 1.9),
                ('Decreasing c=100', e1m['Decreasing c=100'], '--', 1.8),
                ('Fixed epsilon=0.10', e1m['Fixed epsilon=0.10'], '-', 1.9),
                ('UCB1', e1m['UCB1'], '-', 2.0),
            ]
            for name, rec, ls, lw in opt_items:
                w = rec['windows']
                xx = [v['round'] for v in w]
                s = [v['optimal_probability'] for v in w]
                axs[0].plot(xx, [v['mean'] for v in s], color=COLORS[name], label=SHORT[name], lw=lw, ls=ls)
                axs[0].fill_between(xx, [v['low'] for v in s], [v['high'] for v in s],
                                    color=COLORS[name], alpha=0.13, lw=0)
            axs[0].set(xlabel='Round at end of disjoint window', ylabel='Window-averaged optimal selection',
                       xlim=(0, horizon), ylim=(0, 1.03),
                       title='(a) Learning Speed: Optimal-Arm Selection')
            axs[0].xaxis.set_major_formatter(FuncFormatter(_k_fmt))
            axs[0].legend(fontsize=8.0, loc='center right', frameon=True, facecolor='white', framealpha=0.92)

            alloc_keys = [
                ('Random', e1m['Random']),
                ('UCB1', e1m['UCB1']),
                ('Fixed epsilon=0.10', e1m['Fixed epsilon=0.10']),
                ('Decreasing c=100', e1m['Decreasing c=100']),
                ('c-UCB (c=0.10)', c_by_name['c-UCB (c=0.10)']),
                ('Thompson Sampling', e1m['Thompson Sampling']),
                ('c-UCB (c=0.05)', c_by_name['c-UCB (c=0.05)']),
            ]
            im = _plot_allocation_heatmap(
                axs[1], [r for _, r in alloc_keys], [SHORT[n] for n, _ in alloc_keys], ids, probs,
                title='(b) Mean Arm-Selection Allocation (100k Rounds)', fontsize_cell=8.0
            )
            fig.colorbar(im, ax=axs[1], label='Selection fraction', shrink=0.85)
            save(fig, output, 'ucb_c_comparison')

    if e1_long:
        long_m = e1_long['records']['eight_obd_arms']
        runs_l = next(iter(long_m.values()))['runs']
        horizon_l = next(iter(long_m.values()))['horizon']
        order_l = [n for n in ['UCB1', 'Fixed epsilon=0.10', 'Thompson Sampling', 'c-UCB (c=0.05)'] if n in long_m]
        fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.0), layout='constrained')
        start_t = max(1000, horizon_l // 100)
        for name in order_l:
            rec = long_m[name]
            lw = 2.3 if name == 'c-UCB (c=0.05)' else 2.0
            lbl = f"{SHORT[name]} ({rec['final']['regret']['mean']:.1f})"
            line(axs[0], rec, 'regret', name, start=start_t, label=lbl, lw=lw)
            w = rec['windows']
            xx = [v['round'] for v in w]
            s = [v['optimal_probability'] for v in w]
            axs[1].plot(xx, [v['mean'] for v in s], color=COLORS[name], label=SHORT[name], lw=lw)
            axs[1].fill_between(xx, [v['low'] for v in s], [v['high'] for v in s],
                                color=COLORS[name], alpha=0.14, lw=0)
        axs[0].set_yscale('log')
        axs[0].set(xlabel='Simulated round $t$', ylabel='Mean cumulative pseudo-regret $R_t$ (log scale)',
                   xlim=(start_t, horizon_l), ylim=(15, 38000),
                   title=f'(a) E1-long: Cumulative Regret ($T={horizon_l:,}$, $M={runs_l}$)')
        axs[0].legend(fontsize=8.3, loc='upper left', frameon=True, facecolor='white', framealpha=0.93)
        axs[1].axhline(0.9125, ls=':', color='#d55e00', lw=1.1, alpha=0.8)
        axs[1].text(horizon_l * 0.45, 0.855, r'$\epsilon=0.10$ ceiling ($91.25\%$)', fontsize=8.2, color='#d55e00')
        axs[1].set(xlabel='Round at end of disjoint window', ylabel='Window-averaged optimal selection',
                   xlim=(0, horizon_l), ylim=(0, 1.04),
                   title='(b) E1-long: Disjoint-Window Optimal Selection')
        axs[1].legend(fontsize=8.3, loc='center right', bbox_to_anchor=(0.98, 0.62),
                      frameon=True, facecolor='white', framealpha=0.93)
        for ax in axs:
            ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
        save(fig, output, 'long_horizon')


def report_figures(root, profile='full'):
    """Generate crisp vector PDF figures sized natively for NeurIPS 2026 (5.5 in textwidth)."""
    style(8.0)
    root = Path(root)
    out = root / 'report/figures'
    base = root / 'results/data' / profile
    d = pd.read_csv(root / 'data/processed/selected_arms.csv')
    e1 = json.loads((base / 'E1.json').read_text())
    e2 = json.loads((base / 'E2.json').read_text())
    e3 = json.loads((base / 'E3.json').read_text())
    e4 = json.loads((base / 'E4.json').read_text())
    e5 = json.loads((base / 'E5.json').read_text())

    e1m = e1['records']['eight_obd_arms']
    e2m = e2['records']['eight_obd_arms']
    e5m = e5['records']['eight_obd_arms']
    ids = e1['metadata']['environment']['arm_ids']
    probs = e1['metadata']['environment']['probabilities']
    from matplotlib.transforms import ScaledTranslation
    from scipy.stats import t as tdist

    # Fig 1: 8-arm empirical CTR + 95% Wilson CIs (5.5 in native width)
    fig, ax = plt.subplots(figsize=(5.5, 1.92), layout='constrained')
    x = np.arange(len(d))
    for i, row in d.iterrows():
        c = '#18344b' if row['rank'] == 1 else '#007f86'
        yerr = [[100 * (row['ctr'] - row['ctr_low'])], [100 * (row['ctr_high'] - row['ctr'])]]
        ax.errorbar(i, 100 * row['ctr'], yerr=yerr, fmt='o', color=c, capsize=3.0, lw=1.35, ms=4.5)
        ax.text(i, 100 * row['ctr_high'] + 0.045,
                f"{100*row['ctr']:.2f}%\n({int(row['clicks'])})",
                ha='center', va='bottom', fontsize=6.4, color=c, linespacing=0.95,
                fontweight='bold' if row['rank'] == 1 else 'normal')
    p47, p60 = 100 * d['ctr'].iloc[-2], 100 * d['ctr'].iloc[-1]
    ax.plot([6.0, 6.55], [p47, p47], ls=':', color='#18344b', lw=0.8, alpha=0.7)
    ax.plot([6.45, 7.0], [p60, p60], ls=':', color='#18344b', lw=0.8, alpha=0.7)
    ax.annotate('', xy=(6.5, p60), xytext=(6.5, p47),
                arrowprops=dict(arrowstyle='<->', color='#18344b', lw=0.95))
    ax.annotate(r'Top gap $\Delta_{\min}=0.474$ pp (60 vs. 47)',
                xy=(6.45, 0.98), xytext=(1.85, 1.36), fontsize=7.0, color='#18344b',
                bbox=dict(boxstyle='round,pad=0.22', fc='#f4f8fa', ec='#18344b', lw=0.7),
                arrowprops=dict(arrowstyle='->', color='#18344b', lw=0.8))
    ax.set(xticks=x, xticklabels=[f"{int(r.item_id)}*" if r['rank'] == 1 else str(int(r.item_id)) for _, r in d.iterrows()],
           xlabel='OBD item ID (position 2, $n_i\\in[5308,6145]$; clicks in parentheses)',
           ylabel='Empirical CTR (%)', ylim=(0, 1.66))
    save(fig, out, 'fig1_ctr_wilson', extensions=('pdf', 'png'))

    # Fig 2: Main + c-UCB learning curves & c-UCB sensitivity U-curve (5.5 in native width)
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.35), layout='constrained',
                            gridspec_kw={'width_ratios': [1.04, 1.0]})
    compare_items = [
        ('Random', e1m['Random'], '--', 1.3),
        ('UCB1', e1m['UCB1'], '-', 1.6),
        ('Fixed epsilon=0.10', e1m['Fixed epsilon=0.10'], '-', 1.5),
        ('c-UCB (c=0.10)', e5m['c-UCB (c=0.10)'], '-', 1.5),
        ('Decreasing c=100', e1m['Decreasing c=100'], '--', 1.3),
        ('Thompson Sampling', e1m['Thompson Sampling'], '-', 1.6),
        ('c-UCB (c=0.05)', e5m['c-UCB (c=0.05)'], '-', 1.8),
    ]
    short_f2 = {
        'Random': 'Random',
        'UCB1': r'UCB1 ($\sqrt{2}$)',
        'Fixed epsilon=0.10': r'$\epsilon=0.10$',
        'c-UCB (c=0.10)': r'$c$-UCB (0.10)',
        'Decreasing c=100': r'Dec. $c=100$',
        'Thompson Sampling': 'Thompson',
        'c-UCB (c=0.05)': r'$c$-UCB (0.05)',
    }
    for name, rec, ls, lw in compare_items:
        lbl = f"{short_f2[name]} ({rec['final']['regret']['mean']:.1f})"
        line(axs[0], rec, 'regret', name, label=lbl, ls=ls, lw=lw, alpha_band=0.15)
    axs[0].set(xlabel='Simulated round $t$', ylabel='Mean regret $R_t$',
               xlim=(0, 100000), ylim=(0, 680),
               title='(a) E1 & E5: Regret Curves')
    axs[0].xaxis.set_major_formatter(FuncFormatter(_k_fmt))
    axs[0].legend(fontsize=5.8, loc='upper left', frameon=True, facecolor='white', framealpha=0.93,
                  handlelength=1.4, labelspacing=0.20, borderpad=0.3)

    c_recs = sorted(e5m.values(), key=lambda r: r['spec']['ucb_c'])
    cs = [r['spec']['ucb_c'] for r in c_recs]
    means = [r['final']['regret']['mean'] for r in c_recs]
    errs = [r['final']['regret']['high'] - r['final']['regret']['mean'] for r in c_recs]
    meds = [r['final']['regret_quantiles'][2] for r in c_recs]
    axs[1].errorbar(cs, means, yerr=errs, color='#0072b2', marker='o', ms=3.8, lw=1.6, capsize=2.2,
                    label=r'Mean ($\pm$95% CI)')
    axs[1].plot(cs, meds, color='#009e73', marker='s', ms=3.4, lw=1.3, ls='--', label='Median')
    ts_m = e1m['Thompson Sampling']['final']['regret']['mean']
    eg_m = e1m['Fixed epsilon=0.10']['final']['regret']['mean']
    axs[1].axhline(ts_m, color='#009e73', ls=':', lw=1.05, label=f'Thompson ({ts_m:.1f})')
    axs[1].axhline(eg_m, color='#d55e00', ls='-.', lw=0.95, label=rf'$\epsilon=0.10$ ({eg_m:.1f})')
    axs[1].axvspan(0.0085, 0.034, color='#d55e00', alpha=0.07)
    axs[1].text(0.014, 545, 'Lock-in\n(high SD)', ha='center', fontsize=5.8, color='#a64400')
    axs[1].set_xscale('log')
    axs[1].set_xticks(cs)
    axs[1].set_xticklabels([_c_tick_label(c) for c in cs], fontsize=5.8)
    xl2 = axs[1].get_xticklabels()
    xl2[1].set_transform(xl2[1].get_transform() + ScaledTranslation(-3.5 / 72, 0, fig.dpi_scale_trans))
    xl2[2].set_transform(xl2[2].get_transform() + ScaledTranslation(0.5 / 72, 0, fig.dpi_scale_trans))
    xl2[3].set_transform(xl2[3].get_transform() + ScaledTranslation(3.0 / 72, 0, fig.dpi_scale_trans))
    axs[1].set(xlabel=r'Coefficient $c$ (log scale)', ylabel='Final regret $R_{100k}$',
               ylim=(0, 665), title=r'(b) E5: $c$-UCB Sensitivity')
    axs[1].legend(fontsize=5.8, loc='upper center', bbox_to_anchor=(0.48, 0.99),
                  frameon=True, facecolor='white', framealpha=0.94, labelspacing=0.20, borderpad=0.3)
    save(fig, out, 'fig2_main_and_cucb', extensions=('pdf', 'png'))

    # Fig 3: Arm allocation heatmap (6 key policies) + E2 exploration intensity (5.5 in native width)
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.35), layout='constrained',
                            gridspec_kw={'width_ratios': [1.34, 1.0]})
    alloc_keys = [
        ('Random', e1m['Random']),
        ('UCB1', e1m['UCB1']),
        ('Fixed epsilon=0.10', e1m['Fixed epsilon=0.10']),
        ('Decreasing c=100', e1m['Decreasing c=100']),
        ('Thompson Sampling', e1m['Thompson Sampling']),
        ('c-UCB (c=0.05)', e5m['c-UCB (c=0.05)']),
    ]
    short_hm = {
        'Random': 'Random',
        'UCB1': r'UCB1 ($\sqrt{2}$)',
        'Fixed epsilon=0.10': r'$\epsilon=0.10$',
        'Decreasing c=100': r'Dec. $c=100$',
        'Thompson Sampling': 'Thompson',
        'c-UCB (c=0.05)': r'$c$-UCB (0.05)',
    }
    im = _plot_allocation_heatmap(
        axs[0], [r for _, r in alloc_keys], [short_hm[n] for n, _ in alloc_keys],
        ids, probs, title='(a) E1 & E5: Arm Allocation', fontsize_cell=5.5
    )
    xlabels_compact = [f'{arm}*\n{100*p:.2f}%' if j == len(ids) - 1 else f'{arm}\n{100*p:.2f}%'
                       for j, (arm, p) in enumerate(zip(ids, probs))]
    axs[0].set_xticklabels(xlabels_compact, fontsize=5.6)
    axs[0].tick_params(axis='y', labelsize=6.4)
    axs[0].set_xlabel('OBD item ID & CTR (* = best)', fontsize=7.0)
    cb = fig.colorbar(im, ax=axs[0], shrink=0.86, pad=0.02)
    cb.ax.tick_params(labelsize=6.2)

    fixed_e2 = sorted([(n, r) for n, r in e2m.items() if r['spec']['kind'] == 'fixed'],
                      key=lambda kv: kv[1]['spec']['epsilon'])
    dec_e2 = sorted([(n, r) for n, r in e2m.items() if r['spec']['kind'] == 'decreasing'],
                    key=lambda kv: kv[1]['spec']['decay_c'])
    all_e2 = fixed_e2 + dec_e2
    xx = np.arange(len(all_e2))
    e2_means = [r['final']['regret']['mean'] for _, r in all_e2]
    e2_errs = [r['final']['regret']['high'] - r['final']['regret']['mean'] for _, r in all_e2]
    e2_meds = [r['final']['regret_quantiles'][2] for _, r in all_e2]
    e2_cols = ['#d55e00'] * len(fixed_e2) + ['#8b5da7'] * len(dec_e2)
    e2_lbls = [f"{r['spec']['epsilon']:g}" for _, r in fixed_e2] + [
        '10' if r['spec']['decay_c'] == 10 else ('100' if r['spec']['decay_c'] == 100 else '1k')
        for _, r in dec_e2
    ]
    axs[1].bar(xx, e2_means, yerr=e2_errs, color=e2_cols, alpha=0.85, width=0.62, capsize=2.2,
               error_kw=dict(ecolor='#18344b', lw=0.95), label=r'Mean ($\pm$95% CI)')
    axs[1].scatter(xx, e2_meds, marker='D', s=17, color='#18344b', zorder=4, label='Median')
    axs[1].axvline(len(fixed_e2) - 0.5, color='#7f8c8d', ls=':', lw=0.95)
    axs[1].text(2.1, 350, r'Fixed $\epsilon$', ha='center', fontsize=6.4, color='#a64400', fontweight='bold')
    axs[1].text(6.0, 325, r'Dec. $c_{\mathrm{d}}$', ha='center', fontsize=6.4, color='#5e3c99', fontweight='bold')
    axs[1].set(xticks=xx, xticklabels=e2_lbls, ylim=(0, 525),
               xlabel=r'Fixed $\epsilon$  |  Dec. $c_{\mathrm{d}}$',
               ylabel='Final regret $R_{100k}$', title='(b) E2: Exploration Sensitivity')
    axs[1].tick_params(axis='x', labelsize=5.7)
    axs[1].legend(fontsize=5.8, loc='upper right', frameon=True, facecolor='white', framealpha=0.94, borderpad=0.3)
    save(fig, out, 'fig3_allocation_and_eps', extensions=('pdf', 'png'))

    # Fig 4: E3 two-arm gap regret & suboptimal pulls + E4 nested bootstrap (5.5 in native width)
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 2.42), layout='constrained',
                            gridspec_kw={'width_ratios': [1.0, 1.0, 1.24]})
    keys = list(e3['records'])
    gap_vals = [100.0 * abs(next(iter(e3['records'][k].values()))['probabilities'][0] -
                            next(iter(e3['records'][k].values()))['probabilities'][1]) for k in keys]
    pair_lbls = [f"{g:.2f}\n({k.replace('-', ',')})" for g, k in zip(gap_vals, keys)]
    e3_order = [n for n in ['Random', 'UCB1', 'Fixed epsilon=0.10', 'c-UCB (c=0.10)', 'Thompson Sampling', 'c-UCB (c=0.05)']
                if n in next(iter(e3['records'].values()))]
    short_f4 = {
        'Random': 'Random',
        'UCB1': r'UCB1 ($\sqrt{2}$)',
        'Fixed epsilon=0.10': r'$\epsilon=0.10$',
        'c-UCB (c=0.10)': r'$c$-UCB (0.10)',
        'Thompson Sampling': 'Thompson',
        'c-UCB (c=0.05)': r'$c$-UCB (0.05)',
    }
    for name in e3_order:
        rs = [e3['records'][k][name] for k in keys]
        ls = '--' if name == 'Random' else '-'
        lw = 1.6 if name == 'c-UCB (c=0.05)' else 1.35
        yy = [r['final']['regret']['mean'] for r in rs]
        err = [r['final']['regret']['high'] - r['final']['regret']['mean'] for r in rs]
        axs[0].errorbar(gap_vals, yy, yerr=err, label=short_f4[name], color=COLORS[name],
                        marker='o', ms=3.2, lw=lw, ls=ls, capsize=1.8)
        sub_arrs = [np.array(r['replicate_final']['counts'])[:, 1] for r in rs]
        sub_m = [a.mean() for a in sub_arrs]
        sub_err = [float(tdist.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))) for a in sub_arrs]
        axs[1].errorbar(gap_vals, sub_m, yerr=sub_err, label=short_f4[name], color=COLORS[name],
                        marker='o', ms=3.2, lw=lw, ls=ls, capsize=1.8)
    for ax in axs[:2]:
        ax.set_xticks(gap_vals)
        ax.set_xticklabels(pair_lbls, fontsize=5.4)
        ax.set_xlim(min(gap_vals) - 0.10, max(gap_vals) + 0.085)
        ax.set_xlabel(r'Gap $\Delta$ (pp; arm pair)', fontsize=6.8)
        lbls_x = ax.get_xticklabels()
        lbls_x[0].set_transform(lbls_x[0].get_transform() + ScaledTranslation(-5.5 / 72, 0, fig.dpi_scale_trans))
        lbls_x[1].set_transform(lbls_x[1].get_transform() + ScaledTranslation(5.5 / 72, 0, fig.dpi_scale_trans))
    axs[0].set(ylabel=r'Mean $R_{100k}=\Delta N_{\mathrm{sub}}$', ylim=(0, 510),
               title='(a) E3: Regret')
    axs[1].set(ylabel=r'Suboptimal pulls $N_{\mathrm{sub}}$', ylim=(0, 54000),
               title='(b) E3: Errors')
    axs[1].yaxis.set_major_formatter(FuncFormatter(_k_fmt))
    axs[0].annotate('UCB1:\n186→285', xy=(gap_vals[-1], 285), xytext=(0.58, 115),
                    fontsize=5.6, color='#0072b2',
                    arrowprops=dict(arrowstyle='->', color='#0072b2', lw=0.75))
    axs[1].annotate('UCB1:\n39.3k→30.3k', xy=(gap_vals[-1], 30251), xytext=(0.51, 16500),
                    fontsize=5.6, color='#0072b2',
                    arrowprops=dict(arrowstyle='->', color='#0072b2', lw=0.75))

    e4_order = [n for n in ['UCB1', 'Fixed epsilon=0.10', 'c-UCB (c=0.10)', 'Thompson Sampling', 'c-UCB (c=0.05)']
                if n in e4['policies']]
    vals_e4 = [e4['policies'][n]['outer_mean_regret'] for n in e4_order]
    short_e4_map = {
        'UCB1': 'UCB1',
        'Fixed epsilon=0.10': r'$\epsilon$' + '\n0.10',
        'c-UCB (c=0.10)': r'$c$-UCB' + '\n0.10',
        'Thompson Sampling': 'TS',
        'c-UCB (c=0.05)': r'$c$-UCB' + '\n0.05',
    }
    axs[2].boxplot(vals_e4, tick_labels=[short_e4_map[n] for n in e4_order], showmeans=True,
                   widths=0.48, patch_artist=True,
                   boxprops=dict(facecolor='#eef5f9', edgecolor='#18344b', lw=0.8),
                   medianprops=dict(color='#d55e00', lw=1.25),
                   meanprops=dict(marker='^', markerfacecolor='#009e73', markeredgecolor='#18344b', ms=3.8),
                   flierprops=dict(markersize=2.8))
    rng_j = np.random.default_rng(0)
    for idx, v in enumerate(vals_e4, start=1):
        axs[2].scatter(np.full(len(v), idx) + rng_j.uniform(-0.08, 0.08, size=len(v)),
                       v, s=6.5, alpha=0.5, color='#18344b', zorder=3)
    axs[2].text(0.97, 0.94, 'TS, $c=0.05$ < UCB1:\n20/20 worlds\n$c=0.05$ < TS: 20/20\n(Item 60: 99.82%)',
                transform=axs[2].transAxes, ha='right', va='top', fontsize=5.1,
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#b0c4d4', alpha=0.94))
    axs[2].set(ylabel='Outer-world $R_{50k}$', ylim=(10, 420), title='(c) E4: Bootstrap')
    axs[2].set_xlabel(r'$B=20\times M=50$', fontsize=6.8)
    axs[2].tick_params(axis='x', labelsize=5.4)

    handles, lbls = axs[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', bbox_to_anchor=(0.42, 1.15),
               ncol=3, frameon=True, facecolor='white', fontsize=5.8, columnspacing=0.9, handlelength=1.4)
    save(fig, out, 'fig4_gap_and_bootstrap', extensions=('pdf', 'png'))

    # Fig A1 (Appendix): Windowed optimal selection (E1+E5) & E2 learning curves (5.5 in native width)
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.25), layout='constrained')
    opt_items = [
        ('c-UCB (c=0.05)', e5m['c-UCB (c=0.05)'], '-', 1.7),
        ('Thompson Sampling', e1m['Thompson Sampling'], '-', 1.6),
        ('c-UCB (c=0.10)', e5m['c-UCB (c=0.10)'], '-', 1.45),
        ('Decreasing c=100', e1m['Decreasing c=100'], '--', 1.35),
        ('Fixed epsilon=0.10', e1m['Fixed epsilon=0.10'], '-', 1.45),
        ('UCB1', e1m['UCB1'], '-', 1.5),
    ]
    for name, rec, ls, lw in opt_items:
        w = rec['windows']
        xx_w = [v['round'] for v in w]
        s = [v['optimal_probability'] for v in w]
        axs[0].plot(xx_w, [v['mean'] for v in s], color=COLORS[name], label=short_f2[name], lw=lw, ls=ls)
        axs[0].fill_between(xx_w, [v['low'] for v in s], [v['high'] for v in s],
                            color=COLORS[name], alpha=0.12, lw=0)
    axs[0].set(xlabel='Round (end of window)', ylabel='Window optimal fraction',
               xlim=(0, 100000), ylim=(0, 1.04), title='(a) E1 & E5: Optimal Selection')
    axs[0].xaxis.set_major_formatter(FuncFormatter(_k_fmt))
    axs[0].legend(fontsize=5.8, loc='center right', frameon=True, facecolor='white', framealpha=0.92,
                  handlelength=1.4, labelspacing=0.20, borderpad=0.3)

    eps_colors = ['#6a3d9a', '#1f78b4', '#009e73', '#d55e00', '#b15928']
    for j, (name, rec) in enumerate(fixed_e2):
        eps = rec['spec']['epsilon']
        tag = r'$\epsilon=0.00$ (greedy)' if eps == 0 else rf'$\epsilon={eps:.2f}$'
        line(axs[1], rec, 'regret', name, color=eps_colors[j],
             label=f"{tag} ({rec['final']['regret']['mean']:.1f})", lw=1.5)
    axs[1].set(xlabel='Simulated round $t$', ylabel='Mean regret $R_t$',
               xlim=(0, 100000), ylim=(0, 465), title=r'(b) E2: Fixed-$\epsilon$ Trajectories')
    axs[1].xaxis.set_major_formatter(FuncFormatter(_k_fmt))
    axs[1].legend(fontsize=5.8, loc='upper left', frameon=True, facecolor='white', framealpha=0.92,
                  handlelength=1.4, labelspacing=0.20, borderpad=0.3)
    save(fig, out, 'figA1_appendix_curves', extensions=('pdf', 'png'))

    # Fig A2 (Appendix): E1-long (T=1,000,000, M=64) regret (log scale) & window optimal selection
    e1_long_path = base / 'E1_long.json'
    if e1_long_path.exists():
        e1_long = json.loads(e1_long_path.read_text())
        long_m = e1_long['records']['eight_obd_arms']
        horizon_l = next(iter(long_m.values()))['horizon']
        order_l = [n for n in ['UCB1', 'Fixed epsilon=0.10', 'Thompson Sampling', 'c-UCB (c=0.05)'] if n in long_m]
        start_t = max(1000, horizon_l // 100)
        fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.22), layout='constrained')
        for name in order_l:
            rec = long_m[name]
            lw = 1.75 if name == 'c-UCB (c=0.05)' else 1.5
            lbl = f"{short_f2[name]} ({rec['final']['regret']['mean']:.1f})"
            line(axs[0], rec, 'regret', name, start=start_t, label=lbl, lw=lw, alpha_band=0.15)
            w = rec['windows']
            xx_w = [v['round'] for v in w]
            s = [v['optimal_probability'] for v in w]
            axs[1].plot(xx_w, [v['mean'] for v in s], color=COLORS[name], label=short_f2[name], lw=lw)
            axs[1].fill_between(xx_w, [v['low'] for v in s], [v['high'] for v in s],
                                color=COLORS[name], alpha=0.12, lw=0)
        axs[0].set_yscale('log')
        axs[0].set(xlabel='Simulated round $t$', ylabel='Mean regret $R_t$ (log)',
                   xlim=(start_t, horizon_l), ylim=(15, 45000),
                   title='(a) E1-long: Cumulative Regret')
        axs[0].legend(fontsize=5.6, loc='upper left', frameon=True, facecolor='white', framealpha=0.93,
                      handlelength=1.4, labelspacing=0.18, borderpad=0.25)
        axs[1].axhline(0.9125, ls=':', color='#d55e00', lw=0.9, alpha=0.8)
        axs[1].text(horizon_l * 0.40, 0.84, r'$\epsilon=0.10$ ceiling (91.3%)', fontsize=5.6, color='#d55e00')
        axs[1].set(xlabel='Round (end of window)', ylabel='Window optimal fraction',
                   xlim=(0, horizon_l), ylim=(0, 1.04),
                   title='(b) E1-long: Optimal Selection')
        axs[1].legend(fontsize=5.6, loc='center right', bbox_to_anchor=(0.98, 0.62),
                      frameon=True, facecolor='white', framealpha=0.93,
                      handlelength=1.4, labelspacing=0.18, borderpad=0.25)
        for ax in axs:
            ax.xaxis.set_major_formatter(FuncFormatter(_k_fmt))
        save(fig, out, 'figA2_long_horizon', extensions=('pdf', 'png'))

