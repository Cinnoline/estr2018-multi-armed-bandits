"""Build presentation-specific assets from executed E1/E2 records."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mab_project.plotting import style, line, save
import matplotlib.pyplot as plt
import numpy as np

def run(profile='full'):
    data=ROOT/'results/data'/profile
    e1=json.loads((data/'E1.json').read_text())
    e2=json.loads((data/'E2.json').read_text())
    main=e1['records']['eight_obd_arms']
    out=ROOT/'presentation/figures';out.mkdir(parents=True,exist_ok=True)
    style();plt.rcParams.update({'font.size':15,'legend.fontsize':12})
    fig,ax=plt.subplots(figsize=(5,3.2),layout='constrained')
    for name,r in main.items():
        if r['spec']['kind']!='decreasing':line(ax,r,'regret',name)
    ax.set(xlabel='Simulated round',ylabel='Mean pseudo-regret',ylim=(0,None))
    ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    ax.legend(fontsize=12,loc='upper left')
    save(fig,out,'main_regret')

    fixed=[r for r in e2['records']['eight_obd_arms'].values() if r['spec']['kind']=='fixed']
    fig,ax=plt.subplots(figsize=(5,3.2),layout='constrained')
    y=np.array([r['final']['regret']['mean'] for r in fixed])
    err=np.array([r['final']['regret']['high']-r['final']['regret']['mean'] for r in fixed])
    ax.bar(np.arange(len(fixed)),y,yerr=err,capsize=4,color='#007f86')
    ax.set(xticks=np.arange(len(fixed)),xticklabels=[f"{r['spec']['epsilon']:g}" for r in fixed],
           xlabel=r'Fixed exploration probability $\epsilon$',ylabel='Mean final pseudo-regret')
    save(fig,out,'epsilon_sensitivity')
    h=next(iter(main.values()))['horizon'];m=next(iter(main.values()))['runs']
    rows=['\\begin{tabular}{lr}','\\toprule','Policy & Mean $R_T$ \\\\','\\midrule']
    labels={'Random':'Random','Fixed epsilon=0.10':r'$\epsilon$-greedy','UCB1':'UCB1','Thompson Sampling':'Thompson'}
    for name,label in labels.items():
        value=main[name]['final']['regret']['mean']
        rows.append(f'{label} & {value:.1f} \\\\')
    rows+=['\\bottomrule','\\end{tabular}']
    (ROOT/'presentation/results_table.tex').write_text('\n'.join(rows)+'\n')
    (ROOT/'presentation/experiment_settings.tex').write_text(f'\\newcommand{{\\experimentHorizon}}{{{h:,}}}\n\\newcommand{{\\experimentRuns}}{{{m}}}\n')
    print(f'Prepared assets from {profile}: T={h}, independent runs={m}')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['quick','pilot','full'],default='full')
    run(p.parse_args().profile)
