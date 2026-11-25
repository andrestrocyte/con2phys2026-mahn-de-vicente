"""Predictive direction from conditioned, held-out Poisson population models."""
import numpy as np
from scipy.optimize import minimize

from spike_metrics import load, standardized

DIRECTIONS = [(0,1),(2,1),(2,0),(1,0),(1,2),(0,2)]
LAGS = [(1,1),(2,3),(4,6),(7,12)]


def make_counts(trains, duration, dt):
    n = int(np.floor(duration/dt))
    return np.stack([np.bincount(np.floor(t/dt).astype(int),minlength=n)[:n] for t in trains],axis=1)


def task_design(clock, good, n, dt):
    time = np.arange(n)*dt
    cs = clock[good].ravel()
    epoch = np.arange(len(cs))%4
    previous = np.searchsorted(cs,time,side='right')-1
    k = np.maximum(0,previous)
    age = time-cs[k]
    cols = [(previous>=0)&(epoch[k]==j)&(age>=a)&(age<b)
            for j in range(4) for a,b in [(0,.12),(.12,.4),(.4,np.inf)]]
    scaled = np.linspace(0,1,n)
    return np.column_stack([scaled,scaled**2,*cols])


def fit_predict(x,y,folds,penalty=4):
    predictions = np.full(len(y),np.nan)
    for train,test in folds:
        xs = x[train]
        center, sd = xs.mean(0),xs.std(0)
        scale = np.where(sd>1e-8,sd,1)
        xtr = np.column_stack([np.ones(len(xs)),(xs-center)/scale])
        yt = y[train]
        def objective(b):
            eta = xtr @ b
            mu = np.exp(np.clip(eta,-25,25))
            reg = b.copy()
            reg[0] = 0
            return (np.sum(mu-yt*eta)+penalty*np.dot(reg,reg)/2,
                    xtr.T@(mu-yt)+penalty*reg)
        start = np.r_[np.log(max(yt.mean(),1e-4)),np.zeros(x.shape[1])]
        opt = minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-11})
        if not opt.success:
            raise RuntimeError(opt.message)
        eta = opt.x[0]+((x[test]-center)/scale)@opt.x[1:]
        predictions[test] = np.clip(eta,-25,25)
    return predictions


def evaluate(pop, task):
    guard = LAGS[-1][1]
    ends = np.arange(guard,len(pop))
    target = pop[ends]
    cumsum = np.vstack([np.zeros((1,3)),np.cumsum(pop,axis=0)])
    hist = np.column_stack([np.log1p(cumsum[ends-lo+1]-cumsum[ends-hi]) for lo,hi in LAGS])
    x = np.column_stack([hist,task[ends]])
    t = np.arange(len(x))
    folds = [(t[(t<block[0]-guard)|(t>block[-1]+guard)],block) for block in np.array_split(t,5)]
    full = [fit_predict(x,target[:,j],folds) for j in range(3)]
    by_direction = []
    sample = []
    for source,dest in DIRECTIONS:
        use = np.r_[np.arange(12)%3!=source,np.ones(task.shape[1],bool)]
        reduced = fit_predict(x[:,use],target[:,dest],folds)
        y, eta = target[:,dest],full[dest]
        gain = (y*(eta-reduced)-np.exp(eta)+np.exp(reduced))/np.log(2)
        by_direction.append([1000*gain.mean(), gain.sum()/max(1,y.sum())])
        sample.append([np.exp(reduced[:150]).tolist(),np.exp(eta[:150]).tolist(),y[:150].tolist()])
    return by_direction,sample


def analyze(mouse):
    _, duration, trains, groups, clock, good = load(mouse)
    n_unit = min(map(len,groups))
    dt = .04
    counts = make_counts(trains,duration,dt)
    task = task_design(clock,good,len(counts),dt)
    pop_all = np.column_stack([counts[:,ids].sum(1) for ids in groups])
    all_unit, example = evaluate(pop_all,task)
    rng = np.random.default_rng(14000+mouse)
    scores = []
    for _ in range(6):
        pop = np.column_stack([counts[:,rng.choice(ids,n_unit,replace=False)].sum(1) for ids in groups])
        values,_ = evaluate(pop,task)
        scores.append(values)
    reverse,_ = evaluate(pop_all[::-1],task[::-1])
    unconditional,_ = evaluate(pop_all,np.zeros((len(counts),0)))
    return dict(mouse=mouse, bin_seconds=dt, matched_units=n_unit, matched=scores, all_units=all_unit,
                reversed=reverse, without_task=unconditional, example=example)
