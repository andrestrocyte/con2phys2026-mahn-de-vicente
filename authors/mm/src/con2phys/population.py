"""Population measures: dimensionality (Q13), signed modularity (Q14), LZ complexity (Q15)."""

from functools import lru_cache

import numpy as np


def participation_ratio(x):
    """PR of the correlation matrix of x (observations x variables): (sum l)^2 / sum l^2.
    Variables with zero variance are dropped."""
    x = np.asarray(x, dtype=float)
    x = x[:, x.std(axis=0) > 0]
    if x.shape[1] < 2:
        return np.nan
    lam = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))
    return lam.sum() ** 2 / (lam**2).sum()


@lru_cache(maxsize=4)
def set_partitions(n):
    """All partitions of n items as restricted growth strings, shape (Bell(n), n), int8."""
    out = []

    def rec(prefix, m):
        if len(prefix) == n:
            out.append(prefix)
            return
        for c in range(m + 2):
            rec(prefix + (c,), max(m, c))

    rec((0,), 0)
    return np.array(out, dtype=np.int8)


def signed_modularity_matrix(w):
    """B* such that Q* = sum_ij B*_ij delta(c_i, c_j) (Rubinov & Sporns 2011):
    Q* = 1/v+ sum (w+ - s+s+/v+) delta - 1/(v+ + v-) sum (w- - s-s-/v-) delta."""
    w = np.array(w, dtype=float)
    np.fill_diagonal(w, 0)
    wp, wn = np.clip(w, 0, None), np.clip(-w, 0, None)
    sp, sn = wp.sum(axis=1), wn.sum(axis=1)
    vp, vn = wp.sum(), wn.sum()
    b = np.zeros_like(w)
    if vp > 0:
        b += (wp - np.outer(sp, sp) / vp) / vp
    if vn > 0:
        b -= (wn - np.outer(sn, sn) / vn) / (vp + vn)
    return b


def max_signed_modularity(w):
    """Exact maximum of Q* over all partitions (feasible for n <= ~11 nodes).
    Returns (Q*, labels)."""
    b = signed_modularity_matrix(w)
    parts = set_partitions(w.shape[0])
    q = np.zeros(len(parts))
    for k in range(len(parts) // 50_000 + 1):
        p = parts[k * 50_000:(k + 1) * 50_000]
        same = p[:, :, None] == p[:, None, :]
        q[k * 50_000:k * 50_000 + len(p)] = (same * b).sum(axis=(1, 2))
    best = int(np.argmax(q))
    return float(q[best]), parts[best]


def louvain_signed(w, n_runs=50, seed=0):
    """Maximum of Q* found by generalized Louvain (Blondel et al. 2008; 'genlouvain' form that works
    on any modularity matrix, here B* of Rubinov & Sporns 2011) over n_runs random node orders.
    Local moves maximize Q* = sum_ij B*_ij delta(c_i, c_j); communities are then aggregated
    (B_CD = sum of B* over C x D) and moves repeated until nothing changes. Returns (Q*, labels)
    of the best run."""
    b = signed_modularity_matrix(w)
    rng = np.random.default_rng(seed)
    best_q, best_labels = -np.inf, None
    for _ in range(n_runs):
        labels = _louvain_once(b, rng)
        q = float(b[labels[:, None] == labels[None, :]].sum())
        if q > best_q + 1e-12:
            best_q, best_labels = q, labels
    return best_q, best_labels


def _louvain_once(b, rng):
    n = len(b)
    membership = np.arange(n)
    a = b.copy()
    while True:
        m = len(a)
        comm = np.arange(m)
        improved = True
        while improved:
            improved = False
            for i in rng.permutation(m):
                k = np.bincount(comm, weights=a[i], minlength=m)
                k[comm[i]] -= a[i, i]
                own = k[comm[i]]
                k[comm[i]] = -np.inf
                c = int(np.argmax(k))
                if k[c] > own + 1e-12:
                    comm[i] = c
                    improved = True
        _, comm = np.unique(comm, return_inverse=True)
        if comm.max() + 1 == m:  # no merge at this level
            break
        h = np.zeros((m, comm.max() + 1))
        h[np.arange(m), comm] = 1
        a = h.T @ a @ h
        membership = comm[membership]
    return membership


def hqs_null(corr, seed=0):
    """Random correlation matrix with the same mean and variance of the off-diagonal entries as
    `corr` but no structure beyond that (Hirschberger-Qi-Steuer algorithm, as proposed for
    correlation networks by Zalesky, Fornito & Bullmore 2012): C = X X^T with X ~ N(mu, s^2),
    n x m, then normalized to a correlation matrix."""
    rng = np.random.default_rng(seed)
    c = np.asarray(corr, dtype=float)
    n = len(c)
    off = c[~np.eye(n, dtype=bool)]
    e, e_bar, v = np.mean(np.diag(c)), off.mean(), off.var()
    m = max(2, int(np.floor((e ** 2 - e_bar ** 2) / v))) if v > 0 else 2
    mu = np.sqrt(max(e_bar, 0.0) / m)
    sigma = np.sqrt(max(-mu ** 2 + np.sqrt(mu ** 4 + v / m), 1e-12))
    x = rng.normal(mu, sigma, size=(n, m))
    cov = x @ x.T
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def lz_complexity(binary_matrix):
    """Lempel-Ziv (LZ76) complexity of a (channels x time) binary matrix, read time-major
    (all channels at t=0, then t=1, ...) as in Schartner et al. 2015."""
    import antropy

    seq = np.asarray(binary_matrix, dtype=np.uint8).T.ravel()
    return antropy.lziv_complexity(seq, normalize=False)
