"""Independent exploratory checks on the nine unresolved CON²PHYS questions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy import signal, sparse
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis/rigorous'))
from spike_metrics import acf, count_matrix, estimate_waveforms, load, standardized
from decode import bits, held, feature_matrix
from spikes import decode as old_decode
from lfp import fourier_blocks, pair_spectra
from directed import DIRECTIONS

OUT = ROOT / 'results/evidence_review'
STAGES = ROOT / 'results/rigorous'
LFPAIRS = [(0, 1), (0, 2), (1, 2)]


def residual_counts(counts, width):
    blocks = counts[:len(counts)//width*width].reshape(-1, width, counts.shape[1])
    return (blocks-blocks.mean(1,keepdims=True)).reshape(-1, counts.shape[1])


def q4(counts, rng):
    # Conditional randomization preserves each neuron's count per one-second bin.
    c = counts[:len(counts)//10*10].reshape(-1,10,counts.shape[1])
    totals = c.sum(1)
    tri = np.triu_indices(c.shape[-1],1)

    def corr(cube):
        z = standardized((cube-cube.mean(1,keepdims=True)).reshape(-1,c.shape[-1]))
        return ((z.T @ z) / len(z))[tri]
    observed = corr(c)
    null = []
    for _ in range(24):
        # Sequential conditional binomial draws yield a multinomial per block and cell.
        rest = totals.copy()
        bins = []
        for remaining in range(10,1,-1):
            now = rng.binomial(rest, 1/remaining)
            bins.append(now)
            rest -= now
        null.append(np.mean(abs(corr(np.stack([*bins,rest],axis=1)))))
    return dict(abs_r=float(abs(observed).mean()),null=float(np.mean(null)),
                excess=float(abs(observed).mean()-np.mean(null)), signed=float(observed.mean()))


def q3(mouse, lfp):
    events = pd.read_csv(ROOT/f'output/q3-reanalysis/per_mouse/m{mouse:02d}/events.csv',
                         usecols=['area','band','sample','accepted'])
    spatial=json.loads((STAGES/f'ripple_spatial/m{mouse:02d}.json').read_text())['areas']
    sos=signal.butter(3,[2,30],fs=500,btype='bandpass',output='sos')
    out=[]
    for area in (1,2,3):
        x=lfp[f'a{area}c1']
        lo=signal.sosfiltfilt(sos,x)
        ev=events.loc[(events.area==area)&(events.band=='80-200')&events.accepted,'sample'].to_numpy(int)
        scale=1.4826*np.median(abs(lo-np.median(lo)))
        # Peak-to-baseline absolute deflection, with matched windows within 1 s.
        def sample(idx):
            center=lo[idx[...,None]+np.arange(-10,11)]
            base=lo[idx[...,None]+np.arange(-75,-25)].mean(-1)
            return np.max(abs(center-base[...,None]),axis=-1)/scale
        obs=sample(ev)
        shifts=np.array([-500,-375,-250,-125,125,250,375,500])
        null=sample(ev[:,None]+shifts)
        strict=(obs>3)
        d=spatial[area-1]
        out.append(dict(strict_per_min=float(strict.sum()/d['exposure']),
                        excess_per_min=float((strict.sum()-(null>3).mean(1).sum())/d['exposure']),
                        event_deflection=obs.tolist(),controls=null.ravel().tolist(),
                        spatial_excess=float((d['support_two']-np.mean(d['support_null']))/d['exposure'])))
    return out


def field_checks(lfp):
    names=[[f'a{i}c{j}' for j in range(3)] for i in (1,2,3)]
    samples = {'midpoint':[lfp[n[1]] for n in names],
               'depth difference':[lfp[n[2]]-lfp[n[0]] for n in names]}
    out={}
    for name, traces in samples.items():
        ffts=[fourier_blocks(x) for x in traces]
        wpli=[]
        for i,j in LFPAIRS:
            v=pair_spectra(ffts[i],ffts[j])
            wpli.append(float(v[0,8:61].mean()))
        slopes=[]
        for i,j in DIRECTIONS[:3]:
            parts=[]
            for take in [slice(None),slice(0,len(ffts[i])//2),slice(len(ffts[i])//2,None)]:
                x,y=ffts[i][take,8:62],ffts[j][take,8:62]
                coherency=np.mean(x.conj()*y,axis=0)/np.sqrt(np.mean(abs(x)**2,axis=0)*np.mean(abs(y)**2,axis=0)).clip(1e-30)
                parts.append(float(-np.imag(np.vdot(coherency[:-1],coherency[1:]))))
            slopes.append(parts)
        out[name]=dict(wpli=wpli,psi=slopes)
    return out


def waveform_check(waves,width,trains,duration,group):
    valid=np.isfinite(width[group])
    ids=group[valid]
    half=[]
    for i in ids:
        w=waves[i]
        k=w.argmin()
        idx=np.flatnonzero(w <= .5*w[k])
        # Use only the contiguous half-height interval around the trough.
        split=np.split(idx,np.where(np.diff(idx)>1)[0]+1)
        region=next(z for z in split if k in z)
        half.append(len(region)/30)
    wide=width[ids]
    rates=np.array([len(trains[i])/duration for i in ids])
    refractory=np.array([np.mean(np.diff(trains[i])<.002) if len(trains[i])>1 else 0 for i in ids])
    nar=wide<=.35
    return dict(fraction=float(nar.mean()), joint=float((nar & (rates>=10)).mean()),
                half_width=half,width=wide.tolist(),rate=rates.tolist(),refractory=refractory.tolist(),
                broad=int((~nar).sum()),narrow=int(nar.sum()))


def timing_counts(trains,start,end):
    """1–4 ms coincidences and their conditional 20 ms jitter expectation."""
    n=int(np.floor((end-start)/.02))*20
    nb=len(trains)
    binned=[np.floor((t[(t>=start)&(t<start+n*.001)]-start)*1000+1e-8).astype(int).clip(0,n-1) for t in trains]
    rows=np.concatenate(binned)
    cols=np.repeat(np.arange(nb),[len(t) for t in binned])
    fine=sparse.csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,nb))
    coarse=np.stack([np.bincount(t//20,minlength=n//20) for t in binned],axis=1).astype(float)
    same=coarse.T@coarse
    next_bin=coarse[:-1].T@coarse[1:]
    observed=[];expected=[]
    for lag in range(0,9):
        c=(fine[:-lag].T@fine[lag:]).toarray() if lag else (fine.T@fine).toarray()
        observed.append(c)
        expected.append(((20-lag)*same+lag*next_bin)/400)
    return np.array(observed),np.array(expected)


def short_latency(trains,duration):
    cut=np.floor(duration/.04)*.02
    a,na=timing_counts(trains,0.,cut)
    b,nb=timing_counts(trains,cut,duration)
    n=len(trains)
    out=[]
    for observed,expected,held,baseline in [(a,na,b,nb),(b,nb,a,na)]:
        k=observed[1:5].sum(0); mu=expected[1:5].sum(0)
        ko=held[1:5].sum(0); mo=baseline[1:5].sum(0)
        valid=(mu>=10)&(mo>=10)&~np.eye(n,dtype=bool)
        zero=(poisson.sf(observed[0]-1,expected[0])<.001)
        eligible=valid & ~zero
        result=[]
        for tail in (lambda x,e:poisson.sf(x-1,e),poisson.cdf):
            # Poisson tails are screening scores, conditional counts can violate this model.
            discovery=eligible & (tail(k,mu)<.05/max(n*(n-1),1))
            replication=discovery & (tail(ko,mo)<.01)
            result.append([int(discovery.sum()),int(replication.sum())])
        out.append(dict(eligible=int(eligible.sum()),effects=result))
    z=np.divide((a+b-na-nb)[1:5].sum(0), np.sqrt((na+nb)[1:5].sum(0)).clip(1),where=True)
    z[np.eye(n,dtype=bool)]=0
    src,dst=np.unravel_index(abs(z).argmax(),z.shape)
    def profile(x):
        return np.r_[x[:0:-1,dst,src],x[:,src,dst]].tolist()
    return dict(splits=out,example_observed=profile(a+b),example_expected=profile(na+nb))


def baseline_check(clocks,trains,groups,duration):
    end=clocks[1:,0]
    ends=end[(end-clocks[:-1,-1]>=1.)&(clocks[:-1,-1]>=0)&(end<=duration)]
    stops=ends[:,None]+np.arange(-19,1)*.05
    counts=count_matrix(trains,stops-.05,stops).astype(float)
    out=[]
    for g in groups:
        a,b,c=[acf(x[:,:,g]) for x in [counts,counts[::2],counts[1::2]]]
        # Four late bins 300–450 ms divided by early bins 100–250 ms.
        early=float(a[1:5].mean());late=float(a[5:9].mean())
        out.append(dict(early=early,late=late,retention=late/early if early>.005 else None,
                        acf=a.tolist(),split_a=b.tolist(),split_b=c.tolist(),trials=len(ends)))
    return out


def epoch_a(clocks,trains,groups,eligible,labels,rng):
    duration=np.diff(clocks,axis=1)
    idx=np.flatnonzero(eligible & np.isfinite(labels) & (duration>=.20).all(1))
    x=clocks[idx,:3,None]+np.array([0,.1])[None,None,:]
    a=labels[idx].astype(int)
    z=np.log1p(count_matrix(trains,x,x+.1))
    cap=min(map(len,groups))
    area=[]
    for g in groups:
        draws=[np.sort(rng.choice(g,cap,replace=False)) for _ in range(16)] if len(g)>cap else [g]
        scores=[]
        for ids in draws:
            vals=[z[:,k,:,ids].transpose(1,2,0).reshape(len(a),-1) for k in range(3)]
            row=[]
            for features in [*vals,np.column_stack(vals)]:
                p,prior,_=held(features,a,idx,fixed=.1)
                row.append(float((bits(p,a)-bits(prior,a)).mean()))
            scores.append(row)
        area.append(np.mean(scores,axis=0).tolist())
    return dict(scores=area,eligible=len(idx),matched_units=cap)


def decoder_bridge(clock,trains,groups,eligible,u,rng):
    """Cross cap and scoring recipe on the same trials and nested unit draws."""
    idx=np.flatnonzero(eligible & np.isfinite(u['is_variable_A']) & np.isfinite(u['variable_C']))
    features=feature_matrix(trains,clock[idx])
    y=u['is_variable_A'][idx].astype(int)
    n=min(map(len,groups))
    scores=[]
    for g in groups:
        draws=[]
        for _ in range(8):
            ids=rng.choice(g,n,replace=False)
            row=[]
            for selected in [ids[:min(12,n)],ids]:
                x=features[:,:,np.sort(selected)].reshape(len(y),-1)
                row.append(old_decode(x,y,'bits'))
                p,prior,_=held(x,y,idx)
                row.append((bits(p,y)-bits(prior,y)).mean())
            draws.append(row)
        scores.append(np.mean(draws,axis=0).tolist())
    return scores


def graph_trial(counts,groups,rng):
    cap=min(map(len,groups))
    # Alternate 60 s blocks to avoid treating adjacent 100 ms bins as independent splits.
    test=(np.arange(len(counts))//600)%2==1
    out=[]
    for correction in (False,True):
        x=residual_counts(counts,50) if correction else counts
        sides=[standardized(x[test[:len(x)]==flag]) for flag in (0,1)]
        corr=[z.T@z/len(z) for z in sides]
        groups_out=[]
        for g in groups:
            draws=[]
            for _ in range(24):
                ids=np.sort(rng.choice(g,cap,replace=False))
                graphs=[]
                for c in corr:
                    w=np.maximum(c[np.ix_(ids,ids)],0);np.fill_diagonal(w,0)
                    graphs.append(nx.from_numpy_array(w))
                observed=[]
                for a,b in [graphs,graphs[::-1]]:
                    if min(a.size(weight='weight'),b.size(weight='weight'))<=0:
                        continue
                    ps=[nx.community.louvain_communities(a,seed=i) for i in range(4)]
                    p=max(ps,key=lambda q:nx.community.modularity(a,q))
                    observed.append([nx.community.modularity(a,p),nx.community.modularity(b,p)])
                if observed:
                    draws.extend(observed)
            groups_out.append(np.mean(draws,axis=0).tolist() if draws else [None,None])
        out.append(groups_out)
    return out


def analyze(mouse):
    u,duration,trains,groups,clock,eligible=load(mouse)
    rng=np.random.default_rng(90200+mouse)
    starts=np.arange(int(duration*10))*.1
    counts=count_matrix(trains,starts,starts+.1)
    w,width=estimate_waveforms(u['waveform_mean'])
    with np.load(ROOT/f'source/derived_inputs/m{mouse:02d}_lfp.npz') as lfp:
        ripple=q3(mouse,lfp)
        field=field_checks(lfp)
    out=dict(mouse=mouse,q3=ripple,q4=[q4(counts[:,g],rng) for g in groups],field=field,
             q7=[waveform_check(w,width,trains,duration,g) for g in groups],
             q9=[short_latency([trains[i] for i in g],duration) for g in groups],
             q10=baseline_check(clock,trains,groups,duration),
             q11=epoch_a(clock,trains,groups,eligible,u['is_variable_A'],rng),
             q11_bridge=decoder_bridge(clock,trains,groups,eligible,u,rng),
             q14=graph_trial(counts,groups,rng))
    path=OUT/f'm{mouse:02}.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,allow_nan=False))
    tmp.replace(path)
    print(f'mouse {mouse:02}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mouse',nargs='*',type=int)
    parser.add_argument('--workers',default=3,type=int)
    a=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(analyze,a.mouse or range(1,19)))


if __name__=='__main__':
    main()
