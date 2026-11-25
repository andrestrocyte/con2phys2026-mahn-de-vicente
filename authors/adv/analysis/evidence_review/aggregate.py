"""Aggregate exploratory checks over mice and retain paired uncertainty."""
import itertools
import json

import numpy as np
import pandas as pd

from measure import ROOT,OUT,STAGES

AREA=['Area 1','Area 2','Area 3']
UNDIRECTED=['1 ↔ 2','1 ↔ 3','2 ↔ 3']
DIRECTED=['1 → 2','3 → 2','3 → 1']


def collect(docs):
    for d in docs:
        m=d['mouse']
        def row(q,label,values,groups=AREA):
            return [(q,label,m,g,v) for g,v in zip(groups,values)]
        for key,label in [('strict_per_min','Ripple plus slow deflection'),('excess_per_min','Ripple plus deflection, excess over shifts'),('spatial_excess','Multisite candidate excess')]:
            yield from row(3,label,[a[key] for a in d['q3']])
        for key,label in [('excess','100 ms absolute r above 1 s jitter null'),('signed','100 ms signed r after local centering'),('null','Mean absolute r under jitter')]:
            yield from row(4,label,[a[key] for a in d['q4']])
        for name,fields in d['field'].items():
            yield from row(5,'4–30 Hz wPLI² · '+name,fields['wpli'],UNDIRECTED)
            for k,window in enumerate(['all','first half','second half']):
                yield from row(6,'4–30 Hz phase slope · '+name+' · '+window,np.array(fields['psi'])[:,k],DIRECTED)
        yield from row(7,'Width ≤0.35 ms and rate ≥10 Hz (%)',[100*a['joint'] for a in d['q7']])
        yield from row(7,'Median trough half-height width (ms)',[np.median(a['half_width']) for a in d['q7']])
        for threshold in (5,15,20):
            yield from row(7,f'Width ≤0.35 ms and rate ≥{threshold} Hz (%)',
                           [100*np.mean((np.array(a['width'])<=.35)&(np.array(a['rate'])>=threshold))
                            for a in d['q7']])
        for mode,i in [('peak',0),('trough',1)]:
            yield from row(9,f'Replicating short-latency {mode}s (% eligible pairs)',
                           [100*sum(s['effects'][i][1] for s in a['splits'])/max(1,sum(s['eligible'] for s in a['splits']))
                            if sum(s['eligible'] for s in a['splits']) else None for a in d['q9']])
        for k,label in [('early','Early baseline r (100–250 ms)'),('late','Late baseline r (300–450 ms)'),('retention','Baseline retention, late / early')]:
            yield from row(10,label,[a[k] for a in d['q10']])
        names=['Trial start, 0–200 ms','Stimulus, 0–200 ms','Outcome, 0–200 ms','Three early windows combined']
        for k,label in enumerate(names):
            yield from row(11,label,np.array(d['q11']['scores'])[:,k])
        for k,label in enumerate(['Bridge · legacy recipe · cap 12','Bridge · revised recipe · cap 12',
                                  'Bridge · legacy recipe · full match','Bridge · revised recipe · full match']):
            yield from row(11,label,np.array(d['q11_bridge'])[:,k])
        for i,base in enumerate(('whole record','locally detrended')):
            for j,name in enumerate(('training','held-out')):
                yield from row(14,f'{name} Q · {base}',np.array(d['q14'][i],float)[:,j])


def score(rows):
    rng=np.random.default_rng(90226)
    estimates=[]
    comparisons=[]
    for (q,name),sub in rows.groupby(['question','analysis'],sort=False):
        group=sub.group.drop_duplicates()
        mat=sub.pivot(index='mouse',columns='group',values='value').reindex(columns=group).to_numpy()
        def draw(x,alpha):
            x=x[np.isfinite(x)]
            if len(x)<2:
                return [len(x),float(x.mean()) if len(x) else None,None,None]
            means=x[rng.integers(0,len(x),(30000,len(x)))].mean(1)
            return [len(x),x.mean(),*np.quantile(means,[alpha/2,1-alpha/2])]
        for j,g in enumerate(group):
            estimates.append([q,name,g,*draw(mat[:,j],.05)])
        for i,j in itertools.combinations(range(3),2):
            d=mat[:,i]-mat[:,j]
            loo=[np.nanmean(np.delete(d,k)) for k in np.where(np.isfinite(d))[0]]
            comparisons.append([q,name,group.iloc[i],group.iloc[j],*draw(d,.05/3),
                                int(np.sum(d>0)),int(np.sum(d<0)),min(loo,default=None),max(loo,default=None)])
    return (
        pd.DataFrame(estimates,columns=['question','analysis','group','n','mean','lower','upper']),
        pd.DataFrame(comparisons,columns=['question','analysis','group_a','group_b','n','difference','lower','upper',
                                         'a_higher','b_higher','loo_min','loo_max'])
    )


def main():
    docs=[json.loads((OUT/f'm{m:02}.json').read_text()) for m in range(1,19)]
    assert [d['mouse'] for d in docs]==list(range(1,19))
    data=pd.DataFrame(collect(docs),columns=['question','analysis','mouse','group','value'])
    assert not data.duplicated(['question','analysis','mouse','group']).any()
    estimates,contrasts=score(data)
    data.to_csv(OUT/'per_mouse.csv',index=False)
    estimates.to_csv(OUT/'estimates.csv',index=False)
    contrasts.to_csv(OUT/'contrasts.csv',index=False)
    print(estimates.groupby(['question','analysis'],sort=False)['mean'].apply(lambda r: r.round(4).tolist()).to_string())
    for i in (0,1):
        for cond,t in [('eligible',None),('peak',0),('trough',1)]:
            print(i,cond,[sum(d['q9'][a]['splits'][i]['eligible'] if t is None else d['q9'][a]['splits'][i]['effects'][t][1]
                              for d in docs) for a in range(3)])


if __name__=='__main__':
    main()
