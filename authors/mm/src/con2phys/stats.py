"""Hierarchical bootstrap for nested data (observations within mice).

Every questionnaire table asks for a mean and 95% CI per area (or area pair, or
trial segment). Units, channels and pairs are nested in mice, so treating them as
independent makes CIs too narrow. Here we resample at both levels
(Saravanan et al. 2020, "Application of the hierarchical bootstrap to multi-level
data in neuroscience"):

1. resample mice with replacement;
2. within every drawn mouse, resample its observations with replacement,
   separately for each group (area).

The same mouse draw is shared by all groups in a bootstrap iteration. Areas are
recorded simultaneously in the same mice, so this keeps the comparison paired.

Input is a tidy DataFrame with one row per observation, e.g.
    mouse | area | value
    1     | 1    | 3.2      (firing rate of one unit)
"""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd

WEIGHTINGS = ("mouse", "pooled")


def bootstrap_distribution(
    df,
    value="value",
    by="area",
    mouse="mouse",
    n_boot=10_000,
    weighting="mouse",
    seed=0,
):
    """Bootstrap distribution of the group means.

    weighting:
        "mouse"  - mean of per-mouse means; every mouse counts equally.
        "pooled" - mean over all observations; mice with more units weigh more.

    Returns a DataFrame of shape (n_boot, n_groups), one column per group.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    df = df[[mouse, by, value]].dropna()
    mice = np.sort(df[mouse].unique())
    groups = np.sort(df[by].unique())
    rng = np.random.default_rng(seed)

    # One mouse draw per iteration, shared by all groups: (n_boot, n_mice)
    mouse_draw = rng.integers(0, len(mice), size=(n_boot, len(mice)))

    cells = {key: g[value].to_numpy(float) for key, g in df.groupby([mouse, by])}
    out = {}
    for group in groups:
        # Sum and count of the resampled observations in every draw slot
        sums = np.zeros(mouse_draw.shape)
        counts = np.zeros(mouse_draw.shape)
        for m_idx, m in enumerate(mice):
            values = cells.get((m, group))
            if values is None:
                continue  # this mouse has no data for this group
            slots = mouse_draw == m_idx
            # A mouse drawn twice gets two independent resamples of its units
            picks = rng.integers(0, len(values), size=(slots.sum(), len(values)))
            sums[slots] = values[picks].sum(axis=1)
            counts[slots] = len(values)
        out[group] = _combine(sums, counts, weighting)
    return pd.DataFrame(out)


def summarize(
    df,
    value="value",
    by="area",
    mouse="mouse",
    n_boot=10_000,
    weighting="mouse",
    ci=95,
    seed=0,
):
    """Mean and CI per group, ready for the questionnaire table.

    Returns (summary, boots). summary has one row per group with columns
    mean, ci_low, ci_high, n_mice, n_obs. The mean is computed on the
    original data with the same weighting as the bootstrap.
    """
    clean = df[[mouse, by, value]].dropna()
    boots = bootstrap_distribution(clean, value, by, mouse, n_boot, weighting, seed)
    alpha = (100 - ci) / 2
    rows = []
    for group in boots.columns:
        sub = clean[clean[by] == group]
        if weighting == "mouse":
            point = sub.groupby(mouse)[value].mean().mean()
        else:
            point = sub[value].mean()
        rows.append(
            {
                by: group,
                "mean": point,
                "ci_low": np.nanpercentile(boots[group], alpha),
                "ci_high": np.nanpercentile(boots[group], 100 - alpha),
                "n_mice": sub[mouse].nunique(),
                "n_obs": len(sub),
            }
        )
    summary = pd.DataFrame(rows)
    # keep the input so save_result can add the mixed-model check (decision 2026-11-10)
    summary.attrs.update(data=clean, value=value, by=by, mouse=mouse)
    return summary, boots


def compare_groups(boots, ci=95):
    """Pairwise differences between groups from a shared bootstrap.

    For every pair (a, b): mean of a - b, its CI, and a two-sided bootstrap
    p-value (twice the fraction of iterations on the less frequent side of 0).
    """
    alpha = (100 - ci) / 2
    rows = []
    for a, b in combinations(boots.columns, 2):
        diff = (boots[a] - boots[b]).dropna().to_numpy()
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        rows.append(
            {
                "a": a,
                "b": b,
                "diff": diff.mean(),
                "ci_low": np.percentile(diff, alpha),
                "ci_high": np.percentile(diff, 100 - alpha),
                "p_boot": min(p, 1.0),
            }
        )
    return pd.DataFrame(rows)


def rank_probability(boots, highest=True):
    """Fraction of bootstrap iterations in which each group is the highest
    (or lowest). Matches the questionnaire's "which area has the most/least"."""
    valid = boots.dropna()
    winner = valid.idxmax(axis=1) if highest else valid.idxmin(axis=1)
    return winner.value_counts(normalize=True).reindex(boots.columns, fill_value=0.0)


def decide(summary, boots, by="area", highest=True, ci=95):
    """Our answer rule for every question (DECISIONS.md): rank groups by mean; the top
    group is the answer only if the bootstrap CI of its difference to the runner-up
    excludes 0, otherwise "Not enough data / no differences"."""
    ranked = summary.sort_values("mean", ascending=not highest)[by].tolist()
    top, second = ranked[0], ranked[1]
    diff = boots[top] - boots[second]
    alpha = (100 - ci) / 2
    lo, hi = np.nanpercentile(diff, [alpha, 100 - alpha])
    separated = lo > 0 if highest else hi < 0
    return {
        "answer": top if separated else "Not enough data / no differences",
        "top": top,
        "runner_up": second,
        "diff_ci": (lo, hi),
        "p_top": float(rank_probability(boots, highest)[top]),
    }


def _combine(sums, counts, weighting):
    # An iteration where no drawn mouse has data for the group yields NaN
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if weighting == "pooled":
            return sums.sum(axis=1) / counts.sum(axis=1)
        per_slot = sums / counts  # NaN where the mouse has no data for this group
        return np.nanmean(per_slot, axis=1)


def lmm_contrast(data, value, by, mouse, top, runner_up, alpha=0.05):
    """Mixed-model check of the bootstrap answer (decision 2026-11-10): value ~ group with a random
    intercept per mouse and, when there are several observations per mouse and group (units,
    channels), a random intercept per mouse x group (observations nested in mouse x group; Aarts et
    al. 2014). REML fit (statsmodels MixedLM). Returns the top - runner-up contrast (as ranked by
    the bootstrap), its 95% CI and p, the model's group means and the answer by the same rule
    (top if p < alpha, else no differences)."""
    import warnings

    import statsmodels.formula.api as smf

    d = data[[mouse, by, value]].dropna().rename(columns={mouse: "m", by: "g", value: "y"})
    d["g"] = d["g"].astype(str)
    ref, tgt = str(runner_up), str(top)
    nested = d.groupby(["m", "g"]).size().max() > 1
    formula = f"y ~ C(g, Treatment(reference='{ref}'))"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.mixedlm(formula, d, groups="m", vc_formula={"mg": "0 + C(g)"} if nested else None)
        fit = model.fit(reml=True)
    name = f"C(g, Treatment(reference='{ref}'))[T.{tgt}]"
    ci = fit.conf_int().loc[name]
    p = float(fit.pvalues[name])
    means = {ref: float(fit.fe_params["Intercept"])}
    for k, v in fit.fe_params.items():
        if k.startswith("C(g"):
            means[k.split("[T.")[1].rstrip("]")] = float(fit.fe_params["Intercept"] + v)
    return {
        "contrast": f"{tgt} - {ref}",
        "estimate": float(fit.fe_params[name]),
        "ci": [float(ci[0]), float(ci[1])],
        "p": p,
        "answer": top if p < alpha else "Not enough data / no differences",
        "group_means": means,
        "nested_mouse_x_group": bool(nested),
        "converged": bool(fit.converged),
    }
