"""Reproducible historical comparisons and follow-up figures."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'analysis/rigorous'))
from cnsplot_style import cns_rcparams,CNSPLOTS_COMMIT

PREV=ROOT/'results'
REVISED=PREV/'rigorous'
RESULT=PREV/'evidence_review'
DEST=ROOT/'output/jupyter-notebook/evidence-review'
EXPORT=DEST/'figures'
COLORS=['#3C5488','#DC5B3B','#008A72']
AREAS=['Area 1','Area 2','Area 3']
STYLE={**cns_rcparams(),'font.sans-serif':['DejaVu Sans'],'figure.dpi':150,
       'savefig.transparent':False,'axes.titlesize':9,'axes.titleweight':'normal'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig,name,table,inputs):
    EXPORT.mkdir(exist_ok=True,parents=True)
    stem=EXPORT/name
    source=stem.with_name(name+'_plot_data.csv')
    table.to_csv(source,index=False)
    output=[source]
    for ext in ('png','pdf','svg'):
        path=stem.with_suffix('.'+ext)
        fig.savefig(path)
        output.append(path)
    record=dict(figure_inches=fig.get_size_inches().tolist(),style_commit=CNSPLOTS_COMMIT,
                plotting_script_sha256=digest(Path(__file__)),
                inputs={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(set(inputs))},
                outputs={p.name:digest(p) for p in output})
    stem.with_name(name+'_manifest.json').write_text(json.dumps(record,indent=2))
    return stem.with_suffix('.png')


def compare(question):
    paths=[PREV/'summary.json', REVISED/'summary.json', REVISED/'per_mouse.csv']
    old=json.loads(paths[0].read_text())['questions'][question-1]
    new=json.loads(paths[1].read_text())[question-1]
    detail=new['variants'][new['primary']]
    raw=pd.read_csv(paths[2])
    newer=raw[(raw.question==question)&(raw.analysis==new['primary'])].pivot(
        index='mouse',columns='group',values='estimate').reindex(columns=AREAS).to_numpy()
    before=np.array(old['values'])
    prior_est=np.c_[old['means'],old['ci']]
    now_est=np.array(detail['estimates'])[:,:3]
    rows=[]
    with plt.rc_context(STYLE):
        fig, ax=plt.subplots(1,2,figsize=(6.75,2.56),layout='constrained')
        for idx,group in enumerate(AREAS):
            for j,(label,est,vals) in enumerate(zip(['Old','Revised'],[prior_est,now_est],[before,newer])):
                m,lo,hi=est[idx]
                ax[0].errorbar(idx+(.105 if j else -.105),m,yerr=[[m-lo],[hi-m]],fmt='o' if j else 's',
                               mfc=COLORS[idx] if j else 'white',color=COLORS[idx],capsize=2.5,ms=5,
                               label=label if idx==0 else None)
                rows.append(dict(panel='mean',group=group,version=label,mean=m,lo=lo,hi=hi))
                rows.extend(dict(panel='individual',group=group,version=label,mouse=i+1,value=float(y))
                            for i,y in enumerate(vals[:,idx]))
        ax[0].set_xticks(range(3),AREAS)
        ax[0].set(ylabel='log₂ broad:narrow output proxy' if question==9 else 'Held-out log-score gain (bits/trial)',
                  title='a  Cohort means and 95% intervals')
        ax[0].legend()
        if question==9:
            files=sorted((REVISED/'spike_metrics').glob('m*.json'))
            paths+=files
            empty=np.array([[a['class_counts'][1]==0 for a in json.loads(p.read_text())['areas']] for p in files])
            ax[1].bar(range(3),empty.sum(0),color=COLORS,width=.53)
            ax[1].set_xticks(range(3),AREAS)
            ax[1].set(ylim=(0,18),yticks=[0,6,12,18],ylabel='Mice with zero narrow units',
                      title='b  The narrow-unit denominator can be empty')
            for i,count in enumerate(empty.sum(0)):
                ax[1].text(i,count+.35,f'{count}/18',ha='center')
                rows.append(dict(panel='empty denominator',group=AREAS[i],value=int(count)))
            fig.suptitle('Q9  Area 1 still leads on the extracellular spike-output proxy',fontweight='bold',fontsize=11)
        else:
            for i,(v,w) in enumerate(zip(before[:,2]-before[:,1],newer[:,2]-newer[:,1]),1):
                ax[1].plot([-.12,.88],[v,w],'.-',c='#929DA7',alpha=.55,lw=.65,ms=3)
                rows.extend([dict(panel='paired mouse',version='Old',mouse=i,value=v),
                             dict(panel='paired mouse',version='Revised',mouse=i,value=w)])
            prior=next(k for k in old['contrasts'] if k['other']==1)
            gap,lo,hi,_=detail['contrasts']['1-2']
            ax[1].axhline(0,color='#525B63',lw=.7,ls='--')
            for j,(version,values) in enumerate(zip(['Old','Revised'],
                  [[prior['gap'],*prior['ci']],[-gap,-hi,-lo]])):
                m,lo,hi=values
                ax[1].errorbar(j+.14,m,yerr=[[m-lo],[hi-m]],fmt='D',color='#3C5488',ms=5,capsize=3,zorder=4)
                rows.append(dict(panel='paired contrast',version=version,mean=m,lo=lo,hi=hi))
            ax[1].set_xticks([0,1],['Old','Revised'])
            ax[1].set(xlim=(-.33,1.38),ylabel='Area 3 − Area 2 (bits/trial)',
                      title='b  Paired contrast and 98.33% intervals')
            fig.suptitle('Q11  The revised Area 3 lead over Area 2 is uncertain',fontweight='bold',fontsize=11)
        png=save(fig,f'q{question:02d}_old_vs_revised',pd.DataFrame(rows),paths)
        plt.close(fig)
    return png


if __name__=='__main__':
    for q in (9,11):
        print(compare(q))


def followup(q, analyses, ylabel):
    source=RESULT/'per_mouse.csv'
    summary=RESULT/'estimates.csv'
    raw=pd.read_csv(source)
    est=pd.read_csv(summary)
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,len(analyses),figsize=(6.75,2.55),layout='constrained',
                              sharey=True,squeeze=False)
        rows=[]
        titles={
            'Ripple plus slow deflection':'With a slow deflection',
            'Ripple plus deflection, excess over shifts':'Excess above nearby controls',
            '100 ms absolute r above 1 s jitter null':'Absolute correlation above null',
            '100 ms signed r after local centering':'Signed residual correlation',
            '4–30 Hz wPLI² · midpoint':'Midpoint contacts',
            '4–30 Hz wPLI² · depth difference':'Upper minus lower contacts',
            '4–30 Hz phase slope · midpoint · all':'Midpoint contacts',
            '4–30 Hz phase slope · depth difference · all':'Upper minus lower contacts',
            'Width ≤0.35 ms and rate ≥10 Hz (%)':'Narrow and ≥10 spikes/s',
            'Replicating short-latency peaks (% eligible pairs)':'Short-latency peaks',
            'Replicating short-latency troughs (% eligible pairs)':'Short-latency troughs',
            'Baseline retention, late / early':'Late divided by early correlation',
            'Trial start, 0–200 ms':'Trial start',
            'Stimulus, 0–200 ms':'Stimulus onset',
            'Outcome, 0–200 ms':'Outcome onset',
            'held-out Q · whole record':'Whole-record counts',
            'held-out Q · locally detrended':'After local detrending'
        }
        for k,(ax,name) in enumerate(zip(axes[0],analyses)):
            a=est[(est.question==q)&(est.analysis==name)]
            b=raw[(raw.question==q)&(raw.analysis==name)]
            labels=a.group.tolist()
            array=b.pivot(index='mouse',columns='group',values='value').reindex(columns=labels)
            for m,vals in array.iterrows():
                ax.plot(range(3),vals,'.-',color='#8C9AA6',alpha=.52,lw=.6,ms=3)
                rows.extend(dict(analysis=name,group=group,mouse=m,value=v) for group,v in vals.items())
            for i,v in enumerate(a.itertuples()):
                if np.isfinite(v.lower):
                    ax.errorbar(i+.085,v.mean,yerr=[[v.mean-v.lower],[v.upper-v.mean]],fmt='D',
                                color=COLORS[i],ms=4,capsize=2,zorder=4)
                rows.append(dict(analysis=name,group=v.group,mean=v.mean,lower=v.lower,upper=v.upper,n=v.n))
            if q in (3,6,11,14):
                ax.axhline(0,color='#89939E',ls='--',lw=.68,zorder=0)
            ax.set_xticks(range(3),labels)
            ax.set(title=titles[name],xlim=(-.22,2.28))
            if k==0:
                ax.set_ylabel(ylabel)
        png=save(fig,f'q{q:02d}_followup',pd.DataFrame(rows),[source,summary])
        plt.close(fig)
    return png


def ccg():
    path=RESULT/'m01.json'
    d=json.loads(path.read_text())['q9']
    rows=[]
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=(6.75,2.22),layout='constrained')
        for i,(ax,result) in enumerate(zip(axes,d)):
            lag=np.arange(-8,9)
            observed=result['example_observed']
            expected=result['example_expected']
            rows.extend(dict(area=i+1,lag_ms=t,observed=o,jitter_expected=e)
                        for t,o,e in zip(lag,observed,expected))
            ax.axvspan(.5,4.5,color='#E5EDF5',zorder=0)
            ax.step(lag,observed,where='mid',color=COLORS[i],label='Observed')
            ax.plot(lag,expected,'--',color='#36424B',label='20 ms jitter expectation')
            ax.set(title=AREAS[i],xlabel='Lag (ms)')
        axes[0].set_ylabel('Spike-pair count')
        axes[1].legend(loc='upper left',bbox_to_anchor=(0,1.02))
        fig.suptitle('Mouse 01 · illustrative pairs selected for large short-lag deviations',fontsize=9)
        png=save(fig,'q09_correlogram_examples',pd.DataFrame(rows),[path])
        plt.close(fig)
    return png
