"""Spike and task estimators. Independent units of inference are mice."""
import numpy as np
import networkx as nx
from scipy.optimize import least_squares, minimize
from scipy.special import expit, logsumexp
from scipy.stats import pearsonr

def count_matrix(trains, start, end):
    return np.stack([np.searchsorted(t,end)-np.searchsorted(t,start) for t in trains],axis=-1)

def standardized(x):
    sd=x.std(0)
    return (x-x.mean(0))/np.where(sd>1e-12,sd,1)

def split_folds(n):
    indices=np.arange(n)
    for block in np.array_split(indices,5):
        yield (indices[(indices<block[0]-2)|(indices>block[-1]+2)],block)

def decode(x,y,mode):
    """Regularized binary logistic score or equal-prior shrinkage LDA recall."""
    labels, y=np.unique(y,return_inverse=True)
    k=len(labels)
    if k<2: return np.nan
    held=np.full(len(y),np.nan)
    for train,test in split_folds(len(y)):
        counts=np.bincount(y[train],minlength=k)
        if mode=='bits' and counts.min()==0: return np.nan
        mean,sd=x[train].mean(0),x[train].std(0)
        z=np.clip((x-mean)/np.where(sd>1e-8,sd,1),-5,5)
        if mode=='bits':
            X=np.c_[np.ones(len(train)),z[train]]
            Y=y[train]
            def objective(b):
                f=X@b
                return (np.logaddexp(0,f).sum()-Y@f+2*np.dot(b[1:],b[1:]),
                        X.T@(expit(f)-Y)+np.r_[0,4*b[1:]])
            fit=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-9})
            if not fit.success: raise RuntimeError(fit.message)
            s=z[test]@fit.x[1:]+fit.x[0]
            null=counts[y[test]]/len(train)
            p_correct=.98*expit((2*y[test]-1)*s)+.02*null
            held[test]=np.log2(p_correct/null)
        else:
            present=np.flatnonzero(counts)
            centroids=np.stack([z[train][y[train]==c].mean(0) for c in present])
            residual=z[train]-centroids[np.searchsorted(present,y[train])]
            cov=residual.T@residual/max(1,len(train)-k)
            cov=.8*cov+.2*np.eye(cov.shape[0])
            w=np.linalg.solve(cov,centroids.T)
            scores=z[test]@w-.5*np.einsum('ij,ji->i',centroids,w)
            held[test]=present[scores.argmax(1)]==y[test]
    if mode=='bits': return held.mean()
    return 100*np.mean([held[y==c].mean() for c in range(k)])

def directed(pop):
    # Each test block starts a fresh history. Both models see identical targets.
    pairs=[(0,1),(2,1),(2,0),(1,0),(1,2),(0,2)]
    blocks=np.array_split(pop,5)
    cross=[]
    for b in blocks:
        design=np.column_stack([np.ones(len(b)-5)]+[b[5-lag:len(b)-lag] for lag in range(1,6)]+[b[5:]])
        cross.append(design.T@design)
    total=sum(cross)
    scores=[]
    for source,target in pairs:
        idx=np.arange(16)
        reduced=idx[(idx==0)|((idx-1)%3!=source)]
        errors=[]
        for use in (reduced,idx):
            ids=np.r_[use,16+target]
            err=0.
            for test in cross:
                train=(total-test)[np.ix_(ids,ids)]
                beta=np.linalg.lstsq(train[:-1,:-1],train[:-1,-1],rcond=1e-12)[0]
                vec=np.r_[-beta,1.]
                err+=vec@test[np.ix_(ids,ids)]@vec
            errors.append(err)
        scores.append(np.log(errors[0]/errors[1]))
    return np.array(scores)

def timescale(trains,idx,ends):
    # Baseline across-trial covariance; remove the peri-stimulus mean of each bin.
    width=.05
    nbin=10
    left=ends[:,None]+(np.arange(nbin)-nbin)*width
    counts=count_matrix([trains[i] for i in idx],left,left+width).astype(float)
    counts-=counts.mean(0)
    scale=np.mean(counts**2,axis=(0,1))
    good=scale>1e-8
    if good.sum()<3: return np.nan,[],np.nan
    ac=np.array([(counts[:,:-k,good]*counts[:,k:,good]).mean(axis=(0,1))/scale[good] for k in range(1,8)]).mean(1)
    # A and tau with no pedestal. This avoids an underdetermined offset on short baselines.
    t=np.arange(1,8)*50.
    if (ac[:3].mean()<=0): return np.nan,ac,0
    fit=least_squares(lambda p:p[0]*np.exp(-t/p[1])-ac,[max(.03,ac.max()),100.],bounds=([0,10],[2,1000]))
    tau=fit.x[1]
    valid=(10.1<tau<999 and fit.x[0]>.001)
    return tau if valid else np.nan,ac,float(valid)

def analyze(u,trains,T,meta):
    area=u['brain_area']; q={}; diag={}
    rng=np.random.default_rng(4100+int(meta['mouse']))
    ids=[np.flatnonzero(area==a) for a in (1,2,3)]
    rates=np.array([len(t)/T for t in trains])
    q[1]=[rates[i].mean() for i in ids]
    waves=u['waveform_mean'].astype(float)
    waves-=np.median(waves[:,:15],axis=1)[:,None]
    trough=waves.argmin(1)
    peak=np.array([j+np.argmax(w[j:min(j+46,len(w))]) for j,w in zip(trough,waves)])
    widths=(peak-trough)/30
    valid=(trough>0)&(trough<waves.shape[1]-15)&(peak>trough)&(waves.min(1)<0)
    narrow=valid&(widths<=.35)
    q[7]=[100*narrow[i].sum()/max(1,valid[i].sum()) for i in ids]
    diag['narrow_045']=[100*(widths[i][valid[i]]<=.45).mean() for i in ids]
    diag['classified']=[int(valid[i].sum()) for i in ids]
    # Regularise a population firing-output ratio by one spike/s in both pools.
    q[9]=[np.log2((1+rates[i][valid[i]&~narrow[i]].sum())/(1+rates[i][narrow[i]].sum())) for i in ids]
    dt=.1; edges=np.arange(int(np.floor(T/dt))+1)*dt
    bins=count_matrix(trains,edges[:-1],edges[1:]).astype(np.float32)
    n=(len(bins)//50)*50
    blocks=bins[:n].reshape(-1,50,len(trains))
    residual=(blocks-blocks.mean(1,keepdims=True)).reshape(n,-1)
    corr=standardized(residual).T@standardized(residual)/n
    total_corr=standardized(bins).T@standardized(bins)/len(bins)
    def pairs(m,i):return m[np.ix_(i,i)][np.triu_indices(len(i),1)]
    q[4]=[np.abs(pairs(corr,i)).mean() for i in ids]
    diag['raw_abs_r']=[np.abs(pairs(total_corr,i)).mean() for i in ids]
    # A 20 ms pooled train for each area preserves the common acquisition clock.
    length=int(T/.02)
    pop=np.stack([sum(np.bincount((trains[j]/.02).astype(int),minlength=length)[:length] for j in i) for i in ids],axis=1)
    direct=directed(pop);q[6]=direct[:3];diag['six_directions']=direct
    diag['time_reversed']=directed(pop[::-1])[:3]
    yield_rng=np.random.default_rng(7200+int(meta['mouse']))
    match_size=min(12,*map(len,ids))
    matched_flow=[]
    for _ in range(4):
        groups=[yield_rng.choice(i,match_size,replace=False) for i in ids]
        matched_pop=np.stack([sum(np.bincount((trains[j]/.02).astype(int),minlength=length)[:length] for j in i) for i in groups],axis=1)
        matched_flow.append(directed(matched_pop)[:3])
    diag['yield_matched_flow']=np.mean(matched_flow,axis=0)
    tt=np.column_stack([u[k] for k in ('start_time','stim_start','outcome','stop_time')])
    complete=np.isfinite(tt).all(1)&(np.diff(tt,axis=1)>.00001).all(1)&(tt[:,0]>=0)&(tt[:,-1]<=T)
    t=tt[complete];a=u['is_variable_A'][complete];c=u['variable_C'][complete]
    assert len(t)>50 and len(np.unique(a))==2 and len(np.unique(c))>=2
    meta.update({'complete_trials':len(t),'all_trials':len(tt),'A_counts':np.unique(a,return_counts=True)[1], 'C_levels':np.unique(c), 'C_counts':np.unique(c,return_counts=True)[1], 'median_durations':np.median(np.diff(t,axis=1),axis=0)})
    baseline=np.isfinite(tt[:,:2]).all(1)&((tt[:,1]-tt[:,0])>=.5-1e-8)&(tt[:,0]>=0)&(tt[:,1]<T)
    base=tt[baseline,1];meta['baseline_trials']=len(base)
    fits=[timescale(trains,i,base) if len(base)>=30 else (np.nan,[],0) for i in ids]
    q[10]=[f[0] for f in fits];diag['baseline_acf']=[np.asarray(f[1]).tolist() for f in fits]
    duration=np.diff(t,axis=1)
    features=count_matrix(trains,t[:,:3],t[:,1:])/duration[:,:,None]
    matched=np.minimum(.5,duration.min(1));same=count_matrix(trains,t[:,:3],t[:,:3]+matched[:,None])/matched[:,None,None]
    features=np.log1p(features);same=np.log1p(same)
    common=np.isin(c,[0,2])
    diag['common_C']=[decode(features[common,k],c[common],'acc') for k in range(3)]
    dur_bits=decode(np.log(duration),a,'bits')
    diag['duration_A']=dur_bits
    q[12]=[decode(features[:,k],c,'acc') for k in range(3)]
    diag['matched_C']=[decode(same[:,k],c,'acc') for k in range(3)]
    diag['duration_C']=[decode(np.log(duration[:,k:k+1]),c,'acc') for k in range(3)]
    diag['shift_C']=[np.mean([decode(features[:,k],np.roll(c,s),'acc') for s in np.linspace(.15*len(c),.85*len(c),7).astype(int)]) for k in range(3)]
    # Stimulus-to-outcome bins remain inside their own trial.
    starts=np.concatenate([l+np.arange(int(np.floor((r-l)/dt)))*dt for l,r in t[:,1:3]])
    stim=count_matrix(trains,starts,starts+dt).astype(float)
    m=min(12,*map(len,ids));meta['matched_units']=m
    information=[]; info_shift=[]; conditional=[]; dim=[]; mod=[]
    for i in ids:
        ii=[]; ii0=[]; conditional_area=[]; dd=[]; mm=[]
        for rep in range(16):
            cells=np.sort(rng.choice(i,m,replace=False))
            feat=features[:,:,cells].reshape(len(t),-1)
            ii.append(decode(feat,a,'bits'))
            if rep<4:
                conditional_area.append(decode(np.c_[np.log(duration),feat],a,'bits')-dur_bits)
                shift=int((rep+1)*len(a)/5)
                ii0.append(decode(feat,np.roll(a,shift),'bits'))
            z=standardized(stim[:,cells]);cov=z.T@z/len(z)
            dd.append(np.trace(cov)**2/np.sum(cov*cov))
            w=np.maximum(0,total_corr[np.ix_(cells,cells)]).astype(float)
            np.fill_diagonal(w,0)
            g=nx.from_numpy_array(w)
            if g.size(weight='weight')>0:
                comm=nx.community.louvain_communities(g,weight='weight',seed=rep)
                mm.append(nx.community.modularity(g,comm,weight='weight'))
            else:mm.append(0.)
        conditional.append(np.mean(conditional_area))
        information.append(np.mean(ii));info_shift.append(np.mean(ii0));dim.append(np.mean(dd));mod.append(np.mean(mm))
    q[11]=information;q[13]=dim;q[14]=mod;diag['shift_A']=info_shift;diag['added_A_over_duration']=conditional
    return q,diag
