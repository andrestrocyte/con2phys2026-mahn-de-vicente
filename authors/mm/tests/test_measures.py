import numpy as np
import pandas as pd
import pytest

from con2phys.io import Mouse
from con2phys.lfp import band_power, bipolar_psd, welch_psd
from con2phys.spikes import firing_rates
from con2phys.stats import decide, summarize
from con2phys.waveforms import classify_fast_spiking, waveform_features

FS = 500.0


def toy_mouse(n_samples=5000):
    units = pd.DataFrame({"cluster_id": [10, 20, 30], "area": [1, 2, 3]})
    times = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    clusters = np.array([10, 10, 20, 10, 20, 10])
    lfp = {a: np.zeros((2, n_samples)) for a in (1, 2, 3)}
    return Mouse(1, units, times, clusters, np.zeros((3, 128)), lfp, pd.DataFrame())


def test_firing_rates_use_full_duration():
    fr = firing_rates(toy_mouse())  # duration = 5000 / 500 = 10 s
    assert fr.n_spikes.tolist() == [4, 2, 0]
    assert fr.rate_hz.tolist() == pytest.approx([0.4, 0.2, 0.0])


def test_band_power_of_sine_mean_welch():
    t = np.arange(0, 120, 1 / FS)
    amp_v = 100e-6  # 100 µV sine -> power A^2/2 = 5000 µV^2
    x = np.vstack([amp_v * np.sin(2 * np.pi * 10 * t), np.zeros_like(t)])
    freqs, psd = welch_psd(x, average="mean")
    assert band_power(freqs, psd, 1, 100)[0] == pytest.approx(5000, rel=0.05)
    assert band_power(freqs, psd, 1, 100)[1] == 0


def test_median_welch_band_power_of_noise():
    """Median averaging is bias-corrected for noise-like signals such as LFP."""
    sd_v = 50e-6  # white noise, variance 2500 µV^2 spread evenly over 0-250 Hz
    x = sd_v * np.random.default_rng(1).standard_normal((1, int(600 * FS)))
    freqs, psd = welch_psd(x)
    assert band_power(freqs, psd, 1, 100)[0] == pytest.approx(2500 * 99 / 250, rel=0.05)


def test_bipolar_removes_common_signal():
    t = np.arange(0, 60, 1 / FS)
    common = 1e-4 * np.sin(2 * np.pi * 8 * t)
    local = 1e-5 * np.random.default_rng(0).standard_normal((3, len(t)))
    x = common + local
    freqs, pb = bipolar_psd(x)
    _, pu = welch_psd(x)
    assert pb.shape[0] == 2
    assert band_power(freqs, pb, 6, 10).mean() < 0.01 * band_power(freqs, pu, 6, 10).mean()


def synthetic_waveform(ttp_ms, width_ms, inverted=False, fs=30000):
    t = np.arange(128) / fs * 1e3
    w = -np.exp(-((t - 1.4) ** 2) / (2 * width_ms**2)) + 0.4 * np.exp(-((t - 1.4 - ttp_ms) ** 2) / (2 * (2 * width_ms) ** 2))
    return -w if inverted else w


def test_waveform_features_trough_to_peak():
    wf = np.vstack([synthetic_waveform(0.3, 0.08), synthetic_waveform(0.8, 0.15), synthetic_waveform(0.5, 0.1, inverted=True)])
    f = waveform_features(wf)
    assert f.trough_to_peak_ms[0] == pytest.approx(0.3, abs=0.06)
    assert f.trough_to_peak_ms[1] == pytest.approx(0.8, abs=0.1)
    assert f.half_width_ms[0] < f.half_width_ms[1]
    assert f.inverted.tolist() == [False, False, True]


def test_classifier_finds_narrow_cluster():
    rng = np.random.default_rng(0)
    narrow = [synthetic_waveform(rng.normal(0.3, 0.03), rng.normal(0.07, 0.008)) for _ in range(40)]
    broad = [synthetic_waveform(rng.normal(0.8, 0.06), rng.normal(0.15, 0.015)) for _ in range(120)]
    f = waveform_features(np.vstack(narrow + broad))
    fs, _, _ = classify_fast_spiking(f)
    assert fs[:40].all()
    assert not fs[40:].any()


def test_decide_rule():
    rng = np.random.default_rng(0)
    rows = [(m, a, v) for m in range(10) for a, mu in [(1, 1.0), (2, 5.0), (3, 5.0)] for v in rng.normal(mu, 0.5, 20)]
    df = pd.DataFrame(rows, columns=["mouse", "area", "value"])
    summary, boots = summarize(df, n_boot=2000)
    low = decide(summary, boots, highest=False)
    assert low["answer"] == 1
    high = decide(summary, boots, highest=True)  # areas 2 and 3 identical
    assert high["answer"] == "Not enough data / no differences"
    assert high["top"] in (2, 3)
