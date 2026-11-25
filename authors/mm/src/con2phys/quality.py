"""Single-unit quality checks: refractory-period violations, auto- and cross-correlograms,
presence ratio, and a test of whether two highly correlated units are one neuron
(duplicate detection vs. split cluster)."""

import numpy as np

REFRACTORY_S = 0.0015
CENSORED_S = 0.0  # no dead time is documented for this dataset


def isi_violations(spike_times, duration, refractory=REFRACTORY_S, censored=CENSORED_S):
    """Fraction of ISIs shorter than `refractory` and the Hill et al. (2011) estimate of the
    contaminating (false-positive) rate as a fraction of the unit's rate:
    fp = n_viol * T / (2 * N^2 * (t_ref - t_cens)), assuming contaminating spikes are
    Poisson. fp > 0.1 is a common cut-off (e.g. Allen Institute / IBL use similar)."""
    t = np.asarray(spike_times)
    n = len(t)
    if n < 2:
        return np.nan, np.nan
    isi = np.diff(t)
    n_viol = int(np.sum(isi < refractory))
    fp = n_viol * duration / (2 * n**2 * (refractory - censored))
    return n_viol / (n - 1), fp


def presence_ratio(spike_times, duration, bin_s=60.0):
    """Fraction of `bin_s` bins of the recording in which the unit fired at least once."""
    edges = np.arange(0, duration + bin_s, bin_s)
    counts, _ = np.histogram(spike_times, edges)
    return float(np.mean(counts > 0))


def crosscorrelogram(a, b, window_s=0.05, bin_s=0.0005, exclude_self=False):
    """Histogram of b - a for all spike pairs within +/- window_s.
    Returns (bin centers, counts). With exclude_self (a is b) the zero-lag self pairs
    are dropped, which turns it into the autocorrelogram."""
    a, b = np.asarray(a), np.asarray(b)
    edges = np.arange(-window_s, window_s + bin_s / 2, bin_s)
    lo = np.searchsorted(b, a - window_s)
    hi = np.searchsorted(b, a + window_s, side="right")
    diffs = []
    for j in range(int((hi - lo).max(initial=0))):
        idx = lo + j
        ok = idx < hi
        d = b[idx[ok]] - a[ok]
        if exclude_self:
            d = d[d != 0]
        diffs.append(d)
    d = np.concatenate(diffs) if diffs else np.empty(0)
    counts, _ = np.histogram(d, edges)
    return (edges[:-1] + edges[1:]) / 2, counts


def autocorrelogram(t, window_s=0.05, bin_s=0.0005):
    return crosscorrelogram(t, t, window_s, bin_s, exclude_self=True)


def refractory_dip(lags, counts, refractory=REFRACTORY_S, baseline=(0.01, 0.05)):
    """ACG count per bin inside |lag| < refractory divided by the mean count per bin at
    baseline lags; ~0 for a clean unit, ~1 for no refractory period."""
    inner = counts[np.abs(lags) < refractory].mean()
    base = counts[(np.abs(lags) >= baseline[0]) & (np.abs(lags) < baseline[1])].mean()
    return float(inner / base) if base > 0 else np.nan


def shared_spike_fraction(a, b, tol_s=0.0002, max_offset_s=0.001):
    """Fraction of the spikes of the smaller unit that have a spike of the other unit within
    +/- tol_s of the cross-correlogram peak (searched within +/- max_offset_s; the same spike
    detected on two channels can be offset by a few samples). High values mean the same
    spikes were detected twice (duplicate units). Returns (fraction, offset in s)."""
    a, b = np.asarray(a), np.asarray(b)
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    lo = np.searchsorted(big, small - max_offset_s)
    hi = np.searchsorted(big, small + max_offset_s, side="right")
    diffs = []
    for j in range(int((hi - lo).max(initial=0))):
        idx = lo + j
        ok = idx < hi
        diffs.append(big[idx[ok]] - small[ok])
    d = np.concatenate(diffs) if diffs else np.empty(0)
    if d.size == 0:
        return 0.0, 0.0
    edges = np.arange(-max_offset_s, max_offset_s + 1e-9, tol_s / 2)
    h, _ = np.histogram(d, edges)
    k = int(np.argmax(np.convolve(h, np.ones(4), mode="same")))  # 4 bins = tol_s window
    offset = (edges[k] + edges[k + 1]) / 2
    lo = np.searchsorted(big, small + offset - tol_s)
    hi = np.searchsorted(big, small + offset + tol_s, side="right")
    return float(np.mean(hi > lo)), float(offset)


def pair_verdict(shared, viol_merged, viol_a, viol_b, shared_dup=0.5, shared_partial=0.2, viol_factor=2.0, viol_max=0.005):
    """Classify a pair of units.
    - 'duplicate' (shared >= 0.5): most spikes coincide (within 0.2 ms of the CCG peak) ->
      the same spikes were detected twice; merging would double-count them -> drop one.
    - 'partial' (0.2 <= shared < 0.5): a sizeable subset coincides; reported, both kept.
    - 'split': few coincident spikes and the merged train is still clean (< 0.5% ISIs under
      1.5 ms and not more than 2x the worse unit) -> one neuron split in two -> merge.
    - 'distinct': otherwise (two neurons; merging would create refractory violations)."""
    if shared >= shared_dup:
        return "duplicate"
    if shared >= shared_partial:
        return "partial"
    if viol_merged <= viol_max and viol_merged <= viol_factor * max(viol_a, viol_b, 1e-4):
        return "split"
    return "distinct"


def duplicate_groups(pairs, n_spikes):
    """Units to drop so that each group of duplicates (connected through 'duplicate' pairs)
    keeps only its unit with the most spikes. pairs: DataFrame with unit_a, unit_b, verdict;
    n_spikes: dict unit -> spike count. Returns a set of unit ids."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, b in pairs.loc[pairs.verdict == "duplicate", ["unit_a", "unit_b"]].itertuples(index=False):
        parent[find(a)] = find(b)
    groups = {}
    for u in parent:
        groups.setdefault(find(u), []).append(u)
    drop = set()
    for members in groups.values():
        keep = max(members, key=lambda u: n_spikes[u])
        drop.update(u for u in members if u != keep)
    return drop


def analysis_units(quality_csv=None, presence=True):
    """Units used in every spike analysis (decision 2026-11-10): 'good' (Hill contamination
    <= 0.1 and present in >= 90% of 1-min bins) and not the smaller unit of a duplicate group.
    presence=False drops the presence criterion (contamination and duplicates only; used for Q1,
    decision 2026-11-10, because the presence criterion removes low-rate units).
    Reads results/unit_quality.csv (written by notebooks/q00_unit_quality.py).
    Returns a DataFrame with mouse, cluster_id, area."""
    import pandas as pd

    from con2phys.report import RESULTS_DIR

    q = pd.read_csv(quality_csv or RESULTS_DIR / "unit_quality.csv")
    ok = q.good.astype(bool) if presence else (q.fp_hill <= 0.1)
    keep = ok & ~q.duplicate_drop.astype(bool)
    return q.loc[keep, ["mouse", "cluster_id", "area"]].reset_index(drop=True)


def keep_ids(mouse_id, quality_csv=None):
    """Set of cluster_ids of one mouse that pass analysis_units()."""
    u = analysis_units(quality_csv)
    return set(u.cluster_id[u.mouse == mouse_id].astype(int))
