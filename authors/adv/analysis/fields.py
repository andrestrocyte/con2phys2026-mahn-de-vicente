"""Field estimators on three fixed channel ranks and full-length traces."""
import math
import numpy as np
from scipy import signal, ndimage

FS=500
def filt(x,low,high):
    return signal.sosfiltfilt(signal.butter(3,[low,high],btype='bandpass',fs=FS,output='sos'),x).astype(np.float32)

def robust_z(x):
    med=np.median(x); scale=1.4826*np.median(np.abs(x-med))
    return (x-med)/max(scale,np.finfo(float).tiny)

def ordinal(x,starts,ends,delay):
    # Lehmer code for the five samples. Tied raw values are excluded.
    n=len(x)-4*delay
    views=[x[j*delay:j*delay+n] for j in range(5)]
    valid=np.ones(n,dtype=bool)
    code=np.zeros(n,dtype=np.uint8)
    for j in range(4):
        for k in range(j+1,5):
            code+=(views[j]>views[k])*np.uint8(math.factorial(4-j))
            valid &= views[j]!=views[k]
    timeline=np.zeros(n+1,dtype=np.int32)
    lo=np.maximum(0,np.minimum(n,np.ceil(starts*FS).astype(int)))
    hi=np.maximum(lo,np.minimum(n,np.ceil(ends*FS).astype(int)-4*delay))
    np.add.at(timeline,lo,1);np.add.at(timeline,hi,-1)
    mask=timeline[:-1].cumsum()>0
    hist=np.bincount(code[mask&valid],minlength=120)
    p=hist[hist>0]/hist.sum()
    return -np.sum(p*np.log2(p))/np.log2(120),hist.sum()/max(1,mask.sum())

def ripple_events(x, others):
    bp=filt(x,120,200)
    env=robust_z(np.abs(signal.hilbert(bp)))
    slow=robust_z(filt(x,2,30))
    high=env>2
    edges=np.flatnonzero(np.diff(high.astype(np.int8),prepend=0,append=0)).reshape(-1,2)
    # Join short envelope dips within a burst (<= 8 ms).
    if not len(edges):return [],0,None
    splits=np.flatnonzero(edges[1:,0]-edges[:-1,1]>4)+1
    left=np.r_[edges[0,0],edges[splits,0]]
    right=np.r_[edges[splits-1,1],edges[-1,1]]
    valid=(right-left>=10)&(right-left<=60)&(left>=500)&(right<len(x)-500)
    collateral=np.maximum.reduce(others)
    good=[]; relaxed=0; example=None
    for l,r in zip(left[valid],right[valid]):
        k=l+np.argmax(env[l:r])
        if env[k]<5 or np.sum(np.diff(np.signbit(bp[l:r]))!=0)<5:continue
        relaxed+=1
        if np.max(np.abs(slow[k-15:k+16]))<2 or np.max(collateral[k-5:k+6])<3:continue
        good.append(int(k))
        if example is None:
            example=dict(time=float(k/FS),raw=x[k-70:k+71].tolist(),band=bp[k-70:k+71].tolist())
    return good,relaxed,example

def analyze(u,lfp,trains,T,meta):
    q={};diag={};psds=[];powers=[];ppc=[];ent=[];ripple=[];relaxed=[];entropy_slow=[];slopes=[];examples=[]; ppc_depth=[]; powers_depth=[];tie_keep=[]
    centers=[]; burst_rates=[]; recruitment=[]
    start=u['stim_start'];end=u['stop_time'];valid=np.isfinite(start)&np.isfinite(end)&(start>=0)&(end<=T)&(end>start)
    for a in (1,2,3):
        xs=[lfp[f'a{a}c{j}'] for j in range(3)]
        if not all(np.isfinite(x).all() for x in xs): raise ValueError('non-finite LFP')
        centers.append(xs[1])
        f,p=signal.welch(np.stack(xs),fs=FS,nperseg=1000,noverlap=500,axis=1)
        band=(f>=1)&(f<=100)
        by_depth=np.trapezoid(p[:,band],f[band],axis=1)
        powers.append(np.mean(by_depth));powers_depth.append(by_depth);psds.append(p.mean(0)[::4])
        spec=(f>=30)&(f<=70)&(np.abs(f-50)>2)&(np.abs(f-60)>2)
        slopes.append(np.mean([np.polyfit(np.log10(f[spec]),np.log10(v[spec]),1)[0] for v in p]))
        support=[robust_z(np.abs(signal.hilbert(filt(x,120,200)))) for x in (xs[0],xs[2])]
        events,simple,example=ripple_events(xs[1],support)
        exposure=(T-2)/60
        ripple.append(len(events)/exposure);relaxed.append(simple/exposure);examples.append(example)
        ev=np.asarray(events,float)/FS
        sp=np.sort(np.concatenate([trains[j] for j in np.flatnonzero(u['brain_area']==a)]))
        def count(t):
            return np.searchsorted(sp,t+.025)-np.searchsorted(sp,t-.025)
        if len(ev):
            cen=count(ev)
            control=np.stack([count(ev+lag) for lag in np.r_[-np.arange(.20,1,.05),np.arange(.20,1,.05)]])
            burst_rates.append(np.sum(cen>np.quantile(control,.9,axis=0))/exposure)
            recruitment.append((cen.sum()+.5)/(control.mean(0).sum()+.5))
        else:
            burst_rates.append(0.);recruitment.append(None)
        locks=[];h=[];hs=[];keep=[]
        ids=np.flatnonzero(u['brain_area']==a)
        for x in xs:
            analytic=signal.hilbert(filt(x,4,10))
            phase=analytic/np.maximum(np.abs(analytic),np.finfo(np.float32).tiny)
            cell_locks=[]
            for i in ids:
                ts=trains[i]; ix=np.rint(ts[(ts>=1)&(ts<T-1)]*FS).astype(int);n=len(ix)
                if n>=50:
                    v=phase[ix].sum(dtype=np.complex128)
                    cell_locks.append((np.abs(v)**2-n)/(n*(n-1)))
            locks.append(np.mean(cell_locks))
            hv,kv=ordinal(x,start[valid],end[valid],2)
            h.append(hv);keep.append(kv);hs.append(ordinal(x,start[valid],end[valid],8)[0])
        ent.append(np.mean(h));entropy_slow.append(np.mean(hs));tie_keep.append(np.mean(keep))
        ppc.append(np.mean(locks));ppc_depth.append(locks)
    # Imaginary coherency, computed between the middle channels.
    imag=[];classic=[]
    for a,b in ((0,1),(0,2),(1,2)):
        settings=dict(fs=FS,nperseg=1000,noverlap=500)
        f,xy=signal.csd(centers[a],centers[b],**settings)
        xx=signal.welch(centers[a],**settings)[1]; yy=signal.welch(centers[b],**settings)[1]
        coh=xy/np.maximum(np.sqrt(xx*yy),np.finfo(float).tiny)
        band=(f>=4)&(f<=30)
        imag.append(np.mean(np.abs(coh[band].imag)));classic.append(np.mean(np.abs(coh[band])**2))
    q.update({2:powers,3:ripple,5:imag,8:ppc,15:ent})
    diag.update({'ripple_with_spike_burst':burst_rates,'ripple_spike_ratio':recruitment,'relaxed_ripples':relaxed,'ripple_example':examples,'imag_control_msc':classic,'q9_psd_slope':slopes,
                 'slow_entropy':entropy_slow,'untied_fraction':tie_keep,'psd_frequency':f[::4], 'psd':psds,
                 'depth_PPC':ppc_depth,'depth_power':powers_depth})
    return q,diag
