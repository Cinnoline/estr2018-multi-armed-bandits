"""Shared experimental figures and presentation assets; no final-report layouts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS = {'Random':'#7f8c8d','Fixed epsilon=0.10':'#d55e00','UCB1':'#0072b2',
          'Thompson Sampling':'#009e73','Decreasing c=100':'#8b5da7'}
SHORT = {'Random':'Random','Fixed epsilon=0.10':r'$\epsilon$-greedy (0.10)',
         'UCB1':'UCB1','Thompson Sampling':'Thompson sampling'}


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
        'grid.alpha':.18,'axes.axisbelow':True,'pdf.fonttype':42,'svg.fonttype':'none'})


def save(fig, output, name):
    Path(output).mkdir(parents=True,exist_ok=True)
    for extension in ['pdf','png','svg']:
        fig.savefig(Path(output)/f'{name}.{extension}',bbox_inches='tight',dpi=190)
    plt.close(fig)


def line(ax, r, metric, name, color=None, start=1):
    s=r['curves'][metric]; x=np.array(r['rounds']); mask=x>=start
    color=color or COLORS.get(name,'#8b5da7')
    ax.plot(x[mask],np.array(s['mean'])[mask],label=SHORT.get(name,name),color=color,lw=2)
    ax.fill_between(x[mask],np.array(s['low'])[mask],np.array(s['high'])[mask],color=color,alpha=.17,lw=0)


def dataset_figures(processed, output):
    style()
    d=pd.read_csv(Path(processed)/'selected_arms.csv'); x=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(6,3.7),layout='constrained')
    ax.errorbar(x,100*d.ctr,yerr=100*np.vstack([d.ctr-d.ctr_low,d.ctr_high-d.ctr]),
                fmt='o',color='#007f86',capsize=4,lw=1.8)
    ax.set(xticks=x,xticklabels=d.item_id,xlabel='Item ID (fixed selected arms)',
           ylabel='Empirical CTR (%)',ylim=(0,1.5))
    save(fig,output,'ctr_wilson')

    fig,axs=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for ax,key,label,color in [(axs[0],'impressions','Historical impressions','#0072b2'),
                              (axs[1],'clicks','Historical clicks','#d55e00')]:
        ax.bar(x,d[key],color=color);ax.set(xticks=x,xticklabels=d.item_id,xlabel='Item ID',ylabel=label)
    save(fig,output,'historical_counts')

    fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
    ax.bar(x,100*d.relative_se,color='#007f86')
    ax.set(xticks=x,xticklabels=d.item_id,xlabel='Item ID',ylabel='Estimated SE / empirical CTR (%)')
    save(fig,output,'ctr_precision')


def experiment_figures(root, profile='full'):
    style(); root=Path(root)
    output=root/'results/figures'/profile
    base=root/'results/data'/profile
    read=lambda e:json.loads((base/f'{e}.json').read_text()) if (base/f'{e}.json').exists() else None
    e1,e2,e3,e4=[read(e) for e in ['E1','E2','E3','E4']]
    if e1:
        main=e1['records']['eight_obd_arms']
        core={n:r for n,r in main.items() if r['spec']['kind']!='decreasing'}
        fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained')
        for name,r in core.items():line(ax,r,'regret',name)
        ax.set(xlabel='Simulated round',ylabel='Mean cumulative pseudo-regret',ylim=(0,None))
        ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0));ax.legend(fontsize=9)
        save(fig,output,'main_regret')

        fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
        for name,r in core.items():
            line(axs[0],r,'average_reward',name,start=1000)
            w=r['windows']; xx=[v['round'] for v in w]; s=[v['optimal_probability'] for v in w]
            axs[1].plot(xx,[v['mean'] for v in s],color=COLORS[name],label=SHORT[name])
            axs[1].fill_between(xx,[v['low'] for v in s],[v['high'] for v in s],color=COLORS[name],alpha=.15,lw=0)
        axs[0].axhline(max(e1['metadata']['environment']['probabilities']),ls=':',color='black',lw=1)
        axs[0].set(xlabel='Simulated round',ylabel='Average observed reward through round t')
        axs[0].yaxis.set_major_formatter(PercentFormatter(1))
        axs[1].set(xlabel='Round at end of disjoint window',ylabel='Window-averaged optimal selection',ylim=(0,1.02))
        for ax in axs:ax.legend(fontsize=8);ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
        save(fig,output,'main_learning')

        ids=e1['metadata']['environment']['arm_ids']
        allocation=np.array([r['final']['allocation']['mean'] for r in core.values()])
        fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
        im=ax.imshow(allocation,aspect='auto',vmin=0,vmax=1,cmap='YlGnBu')
        for i in range(len(core)):
            for j in range(len(ids)):
                ax.text(j,i,f'{100*allocation[i,j]:.1f}%',ha='center',va='center',fontsize=9,
                        color='white' if allocation[i,j]>.5 else '#18344b')
        ax.set(xticks=np.arange(len(ids)),xticklabels=ids,yticks=np.arange(len(core)),
               yticklabels=[SHORT[n] for n in core],xlabel='Selected item ID')
        ax.grid(False);fig.colorbar(im,ax=ax,label='Fraction of selections',shrink=.8)
        save(fig,output,'arm_allocation')

    if e2:
        policies=e2['records']['eight_obd_arms']
        fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
        fixed=[(n,r) for n,r in policies.items() if r['spec']['kind']=='fixed']
        for j,(name,r) in enumerate(fixed):
            color=['#6a3d9a','#1f78b4','#009e73','#d55e00','#b15928'][j]
            line(axs[0],r,'regret',name,color)
            w=r['windows'];axs[1].plot([v['round'] for v in w],[v['optimal_probability']['mean'] for v in w],label=name,color=color)
        axs[0].set(xlabel='Simulated round',ylabel='Mean cumulative pseudo-regret')
        axs[1].set(xlabel='Round at end of disjoint window',ylabel='Window-averaged optimal selection',ylim=(0,1.03))
        for ax in axs:ax.legend(fontsize=8);ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
        save(fig,output,'epsilon_sensitivity')

        fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
        for j,(name,r) in enumerate((n,r) for n,r in policies.items() if r['spec']['kind']=='decreasing'):
            line(ax,r,'regret',name,plt.get_cmap('plasma')(.15+j*.3))
        ax.set(xlabel='Simulated round',ylabel='Mean cumulative pseudo-regret');ax.legend(fontsize=9)
        save(fig,output,'decreasing_sensitivity')

    if e3:
        fig,axs=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
        keys=list(e3['records'])
        for name in next(iter(e3['records'].values())):
            rs=[e3['records'][k][name] for k in keys]
            gaps=[abs(r['probabilities'][0]-r['probabilities'][1]) for r in rs]
            for ax,metric in [(axs[0],'regret'),(axs[1],'late_optimal')]:
                yy=[r['final'][metric]['mean'] for r in rs]
                err=[r['final'][metric]['high']-r['final'][metric]['mean'] for r in rs]
                ax.errorbar(gaps,yy,yerr=err,label=SHORT[name],color=COLORS[name],marker='o',capsize=3)
            sub=[np.array(r['replicate_final']['counts'])[:,1].mean() for r in rs]
            axs[2].plot(gaps,sub,label=SHORT[name],color=COLORS[name],marker='o')
        for ax in axs:ax.set_xlabel('Actual empirical probability gap');ax.legend(fontsize=8)
        axs[0].set_ylabel('Final mean cumulative pseudo-regret')
        axs[1].set(ylabel='Optimal fraction in final 10%',ylim=(0,1.02))
        axs[2].set_ylabel('Mean suboptimal pulls')
        save(fig,output,'gap_sensitivity')

    if e4:
        fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
        x=np.arange(len(e4['arm_ids']))
        axs[0].bar(x,e4['bootstrap_best_arm_frequency'],color='#007f86')
        axs[0].set(xticks=x,xticklabels=e4['arm_ids'],xlabel='Item ID',ylabel='Within-selection bootstrap best frequency',ylim=(0,1.05))
        labels=list(e4['policies'])
        vals=[e4['policies'][n]['outer_mean_regret'] for n in labels]
        axs[1].boxplot(vals,tick_labels=[SHORT.get(n,n) for n in labels],showmeans=True)
        axs[1].set(ylabel='Conditional mean regret by bootstrap environment')
        axs[1].tick_params(axis='x',labelsize=8)
        save(fig,output,'ctr_bootstrap_sensitivity')
