"""Released units, spike-count interactions, waveform proxies and population structure."""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spikes import count_matrix, standardized

ROOT = Path(__file__).resolve().parents[2]


def load(mouse):
    with np.load(ROOT / f'source/derived_inputs/m{mouse:02d}.npz') as cache:
        u = dict(cache)
    duration = u['n_samples'].item() / 500
    trains = np.split(u['spike_times'], u['spike_times_index'][:-1])
    trains = [t[(t >= 0) & (t < duration)] for t in trains]
    groups = [np.flatnonzero(u['brain_area'] == a) for a in (1, 2, 3)]
    clock = np.column_stack([u[k] for k in ('start_time', 'stim_start', 'outcome', 'stop_time')])
    good = np.isfinite(clock).all(1) & (np.diff(clock, axis=1) > 0).all(1)
    good &= (clock[:, 0] >= 0) & (clock[:, -1] <= duration)
    return u, duration, trains, groups, clock, good


def estimate_waveforms(w):
    w = np.asarray(w, float)
    w = w - np.median(w[:, :15], axis=1, keepdims=True)
    widths = np.full(len(w), np.nan)
    for i, v in enumerate(w):
        trough = v.argmin()
        # Require a positive, interior peak after the trough within 1.5 ms.
        peak = trough + np.argmax(v[trough:trough+46])
        if not (0 < trough < peak < len(v)-1 and v[trough] < 0 < v[peak]):
            continue

        def fractional(k):
            l, c, r = v[k-1:k+2]
            d = l - 2*c + r
            return k + np.clip(.5 * (l-r)/d, -.5, .5) if d else float(k)
        widths[i] = (fractional(peak) - fractional(trough)) / 30
    return w, widths


def local_interactions(counts, rng, repetitions=32):
    n = len(counts) // 50
    cube = counts[:n*50].reshape(n, 50, -1)
    residual = (cube - cube.mean(1, keepdims=True)).reshape(n*50, -1)
    z = standardized(residual)
    tri = np.triu_indices(z.shape[1], 1)
    raw = (z.T @ z / len(z))[tri]
    blocks = z.reshape(n, 50, -1)
    bl = np.arange(n)[:, None, None]
    units = np.arange(z.shape[1])[None, None]
    base = np.arange(50)[None, :, None]
    null = []
    for _ in range(repetitions):
        # Unit-specific circular shifts independently within each 5 s block.
        shift = rng.integers(0, 50, (n, 1, z.shape[1]))
        perm = blocks[bl, (base + shift) % 50, units].reshape(z.shape)
        null.append(np.abs((perm.T @ perm / len(perm))[tri]).mean())
    w = standardized(counts)
    whole = np.abs((w.T @ w / len(w))[tri]).mean()
    return [np.abs(raw).mean()-np.mean(null), np.abs(raw).mean(), raw.mean(), whole, np.mean(null)]



def task_residual(counts, starts, events):
    values = events.ravel()
    prev = np.searchsorted(values,starts,side='right')-1
    age = starts-values[np.maximum(0,prev)]
    state = np.where(prev < 0, 16, 4*(prev%4) + np.digitize(age,[.1,.3,1.]))
    residual = counts.copy()
    t = np.arange(len(counts))
    for block in np.array_split(t,5):
        train = (t<block[0]-10)|(t>block[-1]+10)
        for cell in np.unique(state[block]):
            support = train & (state==cell)
            if support.any():
                select = block[state[block]==cell]
                residual[select] -= counts[support].mean(0)
    return residual


def acf(counts):
    centered = counts - counts.mean(0, keepdims=True)
    sd = np.sqrt(np.sum(centered**2, axis=0, keepdims=True))
    z = np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 0)
    valid = sd[0] > 0
    result = []
    for k in range(1, min(16, counts.shape[1])):
        product = valid[:-k] & valid[k:]
        values = (z[:, :-k] * z[:, k:]).sum(0)
        cell = np.divide((values*product).sum(0), product.sum(0),
                         out=np.full(values.shape[1], np.nan), where=product.sum(0) > 0)
        result.append(np.nanmean(cell))
    return np.asarray(result)


def fit_acf(y, dt, skip=1, offset=True):
    lag = np.arange(1, len(y)+1) * dt
    t, target = lag[skip:], y[skip:]
    if not np.isfinite(target).all():
        return [np.nan] * 4
    lo, hi = ([0, 10, -.5], [2, 1500, .9]) if offset else ([0, 10], [2, 1500])
    def model(p):
        return p[0]*np.exp(-t/p[1]) + (p[2] if offset else 0)
    p = least_squares(lambda p: model(p)-target, [max(.01,target.max()), 140.] + ([0.] if offset else []),
                      bounds=(lo, hi)).x
    r2 = 1 - np.sum((target-model(p))**2) / max(1e-15, np.sum((target-target.mean())**2))
    tau = p[1] if 10.1 < p[1] < 1499 and r2 >= .5 and p[0] >= .005 else np.nan
    return [tau, p[1], r2, p[0]]


def timescales(clock, trains, groups, duration, rng):
    result = {}
    for name, length, dt in [('iti', 1., .05), ('iti40', 1., .04), ('foreperiod', .75, .05)]:
        if name == 'foreperiod':
            left, right = clock[:, 0], clock[:, 1]
        else:
            left, right = clock[:-1, 3], clock[1:, 0]
        ends = right[(right-left >= length-1e-9) & (left >= 0) & (right <= duration)]
        starts = ends[:, None] + np.arange(-round(length/dt), 0)*dt
        if len(ends) < 40:
            continue
        by_area = []
        for ids in groups:
            counts = count_matrix([trains[i] for i in ids], starts, starts+dt).astype(float)
            y = acf(counts)
            fit = fit_acf(y, 1000*dt)
            if name == 'iti':
                blocks = np.array_split(np.arange(len(counts)), 12)
                reps = [fit_acf(acf(counts[np.concatenate([blocks[j] for j in rng.integers(12,size=12)])]), 50)[0]
                        for _ in range(60)]
            else:
                reps = []
            by_area.append(dict(acf=y.tolist(), fit=fit, no_offset=fit_acf(y,1000*dt,offset=False),
                                fit_from_first=fit_acf(y,1000*dt,skip=0), bootstrap=reps))
        result[name] = dict(windows=len(ends), areas=by_area)
    return result


def graph_q(correlation, resolutions, seeds=10):
    weights = np.maximum(0, correlation.copy())
    np.fill_diagonal(weights, 0)
    g = nx.from_numpy_array(weights)
    if not g.size(weight='weight'):
        return [0.] * len(resolutions)
    # Singleton versus all-in-one are also admissible partitions.
    return [max(0., *(nx.community.modularity(
        g, nx.community.louvain_communities(g, seed=seed, resolution=r),
        resolution=r) for seed in range(seeds))) if r <= 1 else max(
            nx.community.modularity(g, nx.community.louvain_communities(g, seed=seed, resolution=r),
                                    resolution=r) for seed in range(seeds)) for r in resolutions]


def population(counts, stim, trial, groups, rng, draws=40):
    z = standardized(counts)
    whole_c = z.T @ z / len(z)
    n = len(counts)//50
    chunks = counts[:n*50].reshape(n, 50, -1)
    detrended = standardized((chunks-chunks.mean(1,keepdims=True)).reshape(n*50,-1))
    det_c = detrended.T @ detrended / len(detrended)
    zs = standardized(stim)
    cov = zs.T @ zs / len(zs)
    residual = stim.copy()
    # Remove mean at each stimulus-aligned 100 ms position.
    positions = np.arange(len(stim)) - np.repeat(np.flatnonzero(np.r_[True,np.diff(trial)!=0]),
                                                  np.bincount(trial)[np.bincount(trial)>0])
    for k in np.unique(positions):
        select = positions==k
        if select.sum() >= 12:
            residual[select] -= stim[select].mean(0)
    zr = standardized(residual)
    rp = zr.T @ zr / len(zr)
    cv_cov = []
    for offset in range(3):
        select = ((trial+offset)//12)%2==0
        if not select.any() or select.all():
            continue
        a, b = (standardized(part) for part in (stim[select],stim[~select]))
        cv_cov.append((a.T @ a/len(a), b.T @ b/len(b)))

    def ratio(c):
        return np.trace(c)**2 / np.sum(c*c)

    n_match = min(map(len, groups))
    dim, modular = [], []
    for group in groups:
        selections = [np.sort(rng.choice(group,n_match,replace=False)) for _ in range(draws)] if len(group) > n_match else [group]
        d, m = [], []
        for units in selections:
            ix = np.ix_(units,units)
            cross = [np.trace(a[ix])*np.trace(b[ix])/np.sum(a[ix]*b[ix]) for a,b in cv_cov]
            d.append([ratio(cov[ix]), np.mean(cross), ratio(rp[ix])])
            m.append(graph_q(whole_c[ix], [.75,1.,1.25]) + graph_q(det_c[ix], [1.]))
        dim.append(dict(draws=d, full=ratio(cov[np.ix_(group,group)])))
        modular.append(dict(draws=m, full=graph_q(whole_c[np.ix_(group,group)],[1.])[0]))
    return dict(matched_units=n_match, bins=len(stim), dimension=dim, modularity=modular)


def analyze(mouse):
    u, duration, trains, groups, clock, good = load(mouse)
    rng = np.random.default_rng(9000 + mouse)
    rates = np.array([len(t)/duration for t in trains])
    windows = np.arange(int(duration//60))*60
    minute = count_matrix(trains,windows,windows+60)/60
    _, widths = estimate_waveforms(u['waveform_mean'])
    cutoffs = [.25,.30,.35,.40,.45,.50]
    edges = np.arange(int(np.floor(duration/.1))+1)*.1
    counts = count_matrix(trains,edges[:-1],edges[1:]).astype(np.float32)
    task_counts = task_residual(counts,edges[:-1],clock[good])
    stim_starts, stim_trials = [], []
    for j, (l,r) in zip(np.flatnonzero(good),clock[good,1:3]):
        begin = l+np.arange(int(np.floor((r-l)/.1)))*.1
        stim_starts.extend(begin)
        stim_trials.extend([j]*len(begin))
    starts = np.asarray(stim_starts)
    stim = count_matrix(trains, starts, starts+.1).astype(float)
    rows = []
    for ids in groups:
        w = widths[ids]
        valid = np.isfinite(w)
        narrow = w <= .35
        broad = valid & ~narrow
        ri, miss = rates[ids], np.diff(minute[:, ids],axis=0)
        # Adjacent change is descriptive and helps identify unstable rate profiles.
        rows.append(dict(rate=[ri.mean(),np.median(ri),np.median(minute[:,ids].mean(1)),
                               (minute[:,ids]>0).mean(),np.mean(abs(miss))],
                         unit_rates=ri.tolist(), widths_ms=w.tolist(), cluster_ids=u['cluster_id'][ids].tolist(),
                         narrow=[(w<=cut).sum()/valid.sum() for cut in cutoffs],
                         waveform_valid=int(valid.sum()), firing_proxy=[np.log2((s+ri[broad].sum())/(s+ri[narrow].sum())) for s in [.1,1,5]],
                         cellclass_rate=[np.mean(ri[broad]) if broad.any() else np.nan,np.mean(ri[narrow]) if narrow.any() else np.nan],
                         class_counts=[broad.sum(),narrow.sum()], interactions=local_interactions(counts[:,ids],rng)))
    for row,ids in zip(rows,groups):
        row['task_conditioned_interaction'] = local_interactions(task_counts[:,ids],rng)[0]
    return dict(mouse=mouse, recording_seconds=duration, areas=rows, complete_trials=int(good.sum()),
                timescale=timescales(clock,trains,groups,duration,rng),
                **population(counts,stim,np.asarray(stim_trials),groups,rng))
