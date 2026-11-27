from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS=['CONTINENT','REGION_WB','INCOME_GRP','ECONOMY']
SHORT={'CONTINENT':'Continent','REGION_WB':'WB region','INCOME_GRP':'Income','ECONOMY':'Economy'}
METRICS=['SSH_mean','SSH_median','q','SSH_CV','SSH_IQR']
RAW=['C_mean','C_median','q','C_CV','C_IQR']


def make_figures(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    root=Path(root)
    out=root/'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(out/(name+'.svg'),bbox_inches='tight')
        plt.close(fig)
    frame=pd.read_csv(root/'data'/'analysis_data.csv')
    fig,axes=plt.subplots(2,2,figsize=(15,10))
    for factor,ax in zip(FACTORS,axes.flat):
        levels=sorted(frame[factor].unique())
        colors=plt.get_cmap('tab20')(np.linspace(0,1,len(levels)))
        for level,color in zip(levels,colors):
            group=frame.loc[frame[factor]==level]
            ax.scatter(group.LONGITUDE,group.LATITUDE,s=3,color=color,label=level,alpha=.7,rasterized=True)
        ax.set(xlim=(-180,180),ylim=(-65,85),xlabel='Longitude',ylabel='Latitude',title=SHORT[factor])
        ax.legend(fontsize=6,loc='lower left',ncol=2,framealpha=.8)
        ax.grid(alpha=.15)
    fig.suptitle('Natural Earth city-point strata (not a complete city census)')
    fig.tight_layout()
    save(fig,'fig1_city_stratification_maps')
    continents=['Africa','Asia','Europe','North America','South America','Oceania']
    groups=[frame.loc[frame.CONTINENT==c,'POP_MAX'].to_numpy() for c in continents]
    cvs=[g.std(ddof=0)/abs(g.mean()) for g in groups]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    axes[0].boxplot(groups,orientation='horizontal',tick_labels=continents,showfliers=False)
    axes[0].set_xscale('log')
    axes[0].set(xlabel='POP_MAX (log display only)',title='Median, quartiles and whiskers')
    axes[1].barh(continents,cvs,color=plt.get_cmap('tab10')(np.arange(6)))
    axes[1].set(xlabel='Population CV (ddof=0)',title='Within-continent relative dispersion')
    fig.tight_layout()
    save(fig,'fig2_continent_population_and_cv')
    path=root/'main'/'fd_raw_statistics.csv'
    if path.exists():
        stats=pd.read_csv(path).set_index('factor').loc[FACTORS]
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for raw,ax in zip(RAW,axes.flat):
            ax.bar([SHORT[f] for f in FACTORS],stats[raw],color='#2878a0')
            ax.set_title(raw+' (before AD-GD normalization)')
            ax.tick_params(axis='x',rotation=20)
        axes.flat[-1].axis('off')
        fig.tight_layout()
        save(fig,'fig3_main_fd_raw_statistics')
    path=root/'baselines'/'fd_native_statistics.csv'
    if path.exists():
        stats=pd.read_csv(path).set_index('factor').loc[FACTORS]
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for metric,ax in zip(['q','qs','RC_2023','BC_2026'],axes.flat):
            ax.bar([SHORT[f] for f in FACTORS],stats[metric],color='#387a42')
            ax.set_title(metric+' (paper-native, no extra scaling)')
        fig.tight_layout()
        save(fig,'fig4_baseline_native_statistics')
    available=[]
    for directory in ['main','baselines']:
        path=root/directory/'fd_significance.csv'
        if path.exists():
            t=pd.read_csv(path)
            col='metric' if directory=='main' else 'method'
            cols=METRICS if directory=='main' else ['q','qs','RC_2023','BC_2026']
            available.append((directory,t.pivot(index='factor',columns=col,values='p_add_one').loc[FACTORS,cols]))
    if available:
        fig,axes=plt.subplots(1,len(available),figsize=(7*len(available),4),squeeze=False)
        for (name,table),ax in zip(available,axes.flat):
            v=table.to_numpy(float)
            ax.imshow(-np.log10(v),cmap='YlOrRd',vmin=0,vmax=4)
            ax.set_xticks(range(len(table.columns)),table.columns,rotation=25)
            ax.set_yticks(range(4),[SHORT[f] for f in FACTORS])
            ax.set_title(name+' FD permutation p-values')
            for i in range(4):
                for j in range(v.shape[1]):
                    ax.text(j,i,f'{v[i,j]:.4g}',ha='center',va='center',fontsize=9)
        fig.tight_layout()
        save(fig,'fig5_fd_significance')
    for convention in ['paper_literal','two_sided_95']:
        path=root/'main'/f'ed_significance_{convention}.csv'
        if not path.exists():
            continue
        table=pd.read_csv(path)
        fig,axes=plt.subplots(1,5,figsize=(21,5),sharey=True)
        for metric,ax in zip(METRICS,axes):
            t=table.loc[table.metric==metric]
            for i,row in enumerate(t.itertuples()):
                color='#b43b34' if row.significant else '#777777'
                ax.plot([row.ci_low,row.ci_high],[i,i],color=color,lw=2)
                ax.scatter([row.difference_paper_index],[i],color=color,s=25)
            ax.axvline(0,color='black',ls='--',lw=.8)
            ax.set_title(metric)
            ax.set_yticks(range(6),[SHORT[a]+' vs '+SHORT[b] for a,b in zip(t.factor_1,t.factor_2)])
            ax.set_xlabel('ED difference / bootstrap interval')
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis='x',style='sci',scilimits=(-3,3))
        fig.suptitle('Main ED: '+convention+'; red = interval excludes zero')
        fig.tight_layout()
        save(fig,'fig6_main_ed_'+convention)
        t=pd.read_csv(root/'main'/f'id_significance_{convention}.csv')
        pairs=list(dict.fromkeys(zip(t.factor_1,t.factor_2)))
        fig,ax=plt.subplots(figsize=(11,6))
        values=np.zeros((len(pairs),5))
        for i,(a,b) in enumerate(pairs):
            for j,metric in enumerate(METRICS):
                row=t.loc[(t.factor_1==a)&(t.factor_2==b)&(t.metric==metric)].iloc[0]
                supported=str(row.bootstrap_supported).lower()=='true'
                values[i,j]=int(supported)
        ax.imshow(values,cmap='Greens',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(5),METRICS)
        ax.set_yticks(range(6),[SHORT[a]+' x '+SHORT[b] for a,b in pairs])
        for i,(a,b) in enumerate(pairs):
            for j,metric in enumerate(METRICS):
                row=t.loc[(t.factor_1==a)&(t.factor_2==b)&(t.metric==metric)].iloc[0]
                ax.text(j,i,str(row.interaction_type)+'\nboot: '+('yes' if values[i,j] else 'no'),
                        ha='center',va='center',color='white' if values[i,j] else 'black')
        ax.set_title('Main ID types and support: '+convention+' (marginal intervals)')
        fig.tight_layout()
        save(fig,'fig7_main_id_'+convention)
    path=root/'main'/'sensitivity_raw_statistics.csv'
    if path.exists():
        table=pd.read_csv(path)
        fig,ax=plt.subplots(figsize=(10,4))
        ax.barh(table.analysis,table.C_CV,color='#2878a0')
        ax.set(xlabel='Raw C_CV',title='Fixed sensitivity analyses: raw CV discrepancy')
        fig.tight_layout()
        save(fig,'fig8_sensitivity_raw_ccv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results-dir',type=Path,required=True)
    make_figures(parser.parse_args().results_dir)
