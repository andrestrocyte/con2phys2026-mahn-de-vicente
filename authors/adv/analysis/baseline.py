"""Fit a short-lag exponential with an explicit slow pedestal in trial-free intervals."""
import numpy as np
from scipy.optimize import least_squares
from spikes import count_matrix

def baseline(u,trains,T):
    previous=u['stop_time'][:-1]; ends=u['start_time'][1:]
    keep=np.isfinite(previous)&np.isfinite(ends)&(ends-previous>=1)&(ends>=1)&(ends<T)
    ends=ends[keep]
    starts=ends[:,None]+(np.arange(20)-20)*.05
    all_counts=count_matrix(trains,starts,starts+.05).astype(float)
    lags=np.arange(1,16)*50
    rows=[]
    for a in (1,2,3):
        counts=all_counts[:,:,u['brain_area']==a]
        counts-=counts.mean(0)
        variance=(counts**2).mean(axis=(0,1))
        use=variance>1e-8
        if len(ends)<50 or use.sum()<3:
            rows.append(dict(tau=None,reason='coverage',acf=[]))
            continue
        acf=np.array([((counts[:,:-k,use]*counts[:,k:,use]).mean(axis=(0,1))/variance[use]).mean() for k in range(1,16)])
        peak=int(np.argmax(acf[:3]))
        def residual(p):return p[0]*np.exp(-lags[peak:]/p[1])+p[2]-acf[peak:]
        fit=least_squares(residual,[max(.02,acf.max()-acf.min()),120.,np.median(acf[-4:])],bounds=([0.,10.,-.5],[2.,1500.,.9]),max_nfev=1000)
        amp,tau,offset=fit.x
        r2=1-(fit.fun**2).sum()/max(1e-15,((acf[peak:]-acf[peak:].mean())**2).sum())
        reason='kept' if 10.1<tau<1499 and r2>=.5 and amp>.001 else ('bound' if tau<=10.1 or tau>=1499 else 'weak decay')
        rows.append(dict(tau=tau if reason=='kept' else None,raw_tau=tau,first_lag_ms=lags[peak],offset=offset,r2=r2,reason=reason,acf=acf))
    return len(ends),rows

