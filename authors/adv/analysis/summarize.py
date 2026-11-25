"""Mouse-level estimates, paired contrasts, outcome choices and sensitivity summaries."""
import csv,itertools,json
from pathlib import Path
import numpy as np
from run import ROOT,native
STATS=ROOT/'results'
LABELS={5:['1 ↔ 2','1 ↔ 3','2 ↔ 3'],6:['1 → 2','3 → 2','3 → 1'],12:['Before stimulus','Stimulus to outcome','After outcome']}
SCALE={2:1e12,6:1e3,8:1e3}
UNITS=['Hz','µV²','events/min','|r|','|Im(coherency)|','10⁻³ log ratio','% of units','10⁻³ PPC','log₂ rate ratio','ms','bits/trial','% balanced accuracy','effective dimensions','modularity Q','normalized entropy']
MINIMIZE={1,10,14}
def interval(x,seed=0,level=.95):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if len(x)<2:return [None,None]
    rng=np.random.default_rng(seed)
    means=x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
    return np.quantile(means,[(1-level)/2,(1+level)/2]).tolist()
def mean(x):
    v=np.asarray(x);v=v[np.isfinite(v)];return v.mean() if len(v)>0 else np.nan
def main():
    docs=[json.loads((STATS/f'm{i:02d}.json').read_text()) for i in range(1,19)]
    assert all('iti_fits' in d['diagnostics'] for d in docs)
    summary=[];data_rows=[];contrast_rows=[]
    for q in range(1,16):
        x=np.array([d['q'][str(q)] for d in docs],float)*SCALE.get(q,1)
        labels=LABELS.get(q,['Area 1','Area 2','Area 3'])
        means=np.array([mean(z) for z in x.T]);n=np.isfinite(x).sum(0)
        lohi=[interval(v,17000+q) for v in x.T]
        s=-1 if q in MINIMIZE else 1
        lead=int(np.nanargmax(s*means));contrasts=[]
        ok=True
        for a,b in itertools.combinations(range(3),2):
            v=x[:,a]-x[:,b];valid=np.isfinite(v);n_pair=int(valid.sum())
            ci=interval(v,32000+q,1-.05/3)
            pair=dict(q=q,first=labels[a],second=labels[b],n=n_pair,delta=float(mean(v)),lower=ci[0],upper=ci[1])
            contrast_rows.append(pair)
            if lead in (a,b):
                d=v*(s if a==lead else -s)
                ci_w=interval(d,32000+q,1-.05/3)
                contrasts.append(dict(other=b if a==lead else a,n=n_pair,gap=mean(d),ci=ci_w,wins=int((d>0).sum())))
                ok=ok and n_pair>=9 and ci_w[0] is not None and ci_w[0]>0
        if q==3:
            # Require the candidate-density ordering to survive local-spike corroboration.
            stricter=np.array([d['diagnostics']['ripple_with_spike_burst'] for d in docs],float)
            ok=ok and np.argmax(stricter.mean(0))==lead
        if q==6:ok=ok and means[lead]>0
        if q==11:ok=ok and lohi[lead][0]>0
        if q==12:
            null=np.array([d['diagnostics']['shift_C'][lead] for d in docs],float)
            ok=ok and interval(x[:,lead]-null,401)[0]>0
        choice=lead if ok else 3
        summary.append(dict(q=q,labels=labels,unit=UNITS[q-1],means=means,ci=lohi,n=n,choice=choice,lead=lead,contrasts=contrasts,values=x))
        for i,r in enumerate(x):
            for j,val in enumerate(r):data_rows.append(dict(mouse=i+1,q=q,group=labels[j],value=val if np.isfinite(val) else '',unit=UNITS[q-1]))
    for path,rows in [('per_mouse.csv',data_rows),('paired_contrasts.csv',contrast_rows)]:
        with (STATS/path).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    meta=[d['meta'] for d in docs]
    summary=dict(questions=summary,meta=meta)
    (STATS/'summary.json').write_text(json.dumps(native(summary),indent=2,allow_nan=False))
    for row in summary['questions']:
        print(row['q'],['%.4g'%m for m in row['means']],row['n'],row['labels'][row['choice']] if row['choice']<3 else 'unresolved')
if __name__=='__main__':main()
