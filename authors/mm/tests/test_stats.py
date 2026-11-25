import numpy as np
import pandas as pd
import pytest

from con2phys.stats import compare_groups, rank_probability, summarize

TRUE_MEANS = {1: 5.0, 2: 3.0, 3: 8.0}


def simulate(seed, n_mice=18, mouse_sd=2.0, unit_sd=3.0, true_means=TRUE_MEANS):
    """Units nested in mice; each mouse has an offset shared by its areas."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_mice):
        offset = rng.normal(0, mouse_sd)
        for area, mu in true_means.items():
            n_units = rng.integers(5, 40)
            for v in rng.normal(mu + offset, unit_sd, n_units):
                rows.append((m, area, v))
    return pd.DataFrame(rows, columns=["mouse", "area", "value"])


def test_point_estimates_close_to_truth():
    summary, _ = summarize(simulate(0), n_boot=2000)
    for _, row in summary.iterrows():
        assert row["mean"] == pytest.approx(TRUE_MEANS[row["area"]], abs=1.5)
        assert row["ci_low"] < row["mean"] < row["ci_high"]
        assert row["n_mice"] == 18


def test_coverage_near_nominal():
    """Across simulated datasets the 95% CI should contain the truth ~95% of the time.
    A naive unit-level bootstrap would fall well short because of the mouse offsets."""
    hits = 0
    n_sims = 100
    for seed in range(n_sims):
        summary, _ = summarize(simulate(seed), n_boot=1000, seed=seed)
        row = summary[summary["area"] == 1].iloc[0]
        hits += row["ci_low"] <= TRUE_MEANS[1] <= row["ci_high"]
    assert hits / n_sims >= 0.85


def test_paired_comparison_is_tighter_than_separate_cis():
    """Shared mouse draws cancel the large mouse offsets in differences."""
    df = simulate(1, mouse_sd=5.0, unit_sd=1.0)
    summary, boots = summarize(df, n_boot=2000)
    width_area1 = (summary.ci_high - summary.ci_low).iloc[0]
    diff = compare_groups(boots).query("a == 1 and b == 2").iloc[0]
    assert diff["ci_high"] - diff["ci_low"] < width_area1 / 2
    assert diff["ci_low"] > 0  # area 1 (5) really is above area 2 (3)
    assert diff["p_boot"] < 0.01


def test_no_difference_gives_large_p():
    df = simulate(2, true_means={1: 4.0, 2: 4.0, 3: 4.0})
    _, boots = summarize(df, n_boot=2000)
    assert (compare_groups(boots)["p_boot"] > 0.01).all()


def test_missing_cells_and_nans():
    df = simulate(3)
    df = df[~((df.mouse == 0) & (df.area == 3))]  # mouse 0 lacks area 3
    df.loc[df.index[:5], "value"] = np.nan
    summary, boots = summarize(df, n_boot=500)
    assert summary.set_index("area").loc[3, "n_mice"] == 17
    assert boots.notna().all().all()


def test_weightings_differ_when_unit_counts_are_unbalanced():
    df = pd.DataFrame(
        {
            "mouse": [0] * 10 + [1],
            "area": [1] * 11,
            "value": [0.0] * 10 + [10.0],
        }
    )
    by_mouse, _ = summarize(df, n_boot=200, weighting="mouse")
    pooled, _ = summarize(df, n_boot=200, weighting="pooled")
    assert by_mouse["mean"].iloc[0] == pytest.approx(5.0)
    assert pooled["mean"].iloc[0] == pytest.approx(10 / 11)


def test_rank_probability():
    _, boots = summarize(simulate(4), n_boot=1000)
    p_high = rank_probability(boots, highest=True)
    p_low = rank_probability(boots, highest=False)
    assert p_high.sum() == pytest.approx(1.0)
    assert p_high.idxmax() == 3
    assert p_low.idxmax() == 2


def test_bad_weighting_raises():
    with pytest.raises(ValueError):
        summarize(simulate(5), weighting="median")


def test_lmm_contrast_detects_and_rejects():
    from con2phys.stats import lmm_contrast

    rng = np.random.default_rng(0)
    rows = []
    for m in range(12):
        mouse_off = rng.normal(0, 1)
        for g, eff in ((1, 0.0), (2, 1.0), (3, 0.9)):
            ga = rng.normal(0, 0.2)
            rows += [{"mouse": m, "area": g, "v": mouse_off + eff + ga + rng.normal(0, 1)} for _ in range(20)]
    df = pd.DataFrame(rows)
    r = lmm_contrast(df, "v", "area", "mouse", top=2, runner_up=1)
    assert r["answer"] == 2 and r["p"] < 0.001 and r["nested_mouse_x_group"]
    r2 = lmm_contrast(df, "v", "area", "mouse", top=2, runner_up=3)
    assert r2["answer"] == "Not enough data / no differences"


def test_summarize_keeps_data_for_lmm():
    df = pd.DataFrame({"mouse": [1, 1, 2, 2], "area": [1, 2, 1, 2], "v": [1.0, 2.0, 1.5, 2.5]})
    s, _ = summarize(df, value="v", n_boot=50)
    assert s.attrs["value"] == "v" and len(s.attrs["data"]) == 4
