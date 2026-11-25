import numpy as np

from con2phys.ripples import coincident_in_all_areas, detect_ripples, sharp_wave_z

FS = 500.0


def background(n_s, seed=0):
    rng = np.random.default_rng(seed)
    pink = np.cumsum(rng.standard_normal(int(n_s * FS)))  # strong low frequencies
    pink -= np.convolve(pink, np.ones(250) / 250, mode="same")
    return pink * 0.05 + rng.standard_normal(int(n_s * FS))


def test_detects_ripples_and_rejects_broadband_spikes():
    x = background(120)
    t = np.arange(len(x)) / FS
    ripple_times = np.arange(10, 110, 10.0)
    for rt in ripple_times:  # 60 ms, 170 Hz bursts
        x += 4 * (np.abs(t - rt) < 0.03) * np.sin(2 * np.pi * 170 * t)
    for st in ripple_times + 5:  # sharp biphasic transients (broadband, artifact/spike-like)
        x += -60 * (t - st) / 0.002 * np.exp(-((t - st) ** 2) / (2 * 0.002**2))
    ev = detect_ripples(x)
    good = ev[ev.narrowband]
    assert len(good) == len(ripple_times)
    assert np.allclose(np.sort(good.peak_s), ripple_times, atol=0.03)
    assert not ev[~ev.narrowband].empty  # artifacts were detected but flagged


def test_sharp_wave_detected_on_offset_channel():
    n = int(30 * FS)
    lfp = np.random.default_rng(1).standard_normal((12, n))
    peaks = np.array([5.0, 15.0, 25.0])
    t = np.arange(n) / FS
    for p in peaks:
        lfp[7] += -6 * np.exp(-((t - p) ** 2) / (2 * 0.02**2))  # sharp wave 5 channels away
    z = sharp_wave_z(lfp, ripple_channel=2, peak_times=np.concatenate([peaks, [10.0]]))
    assert (z[:3] > 3).all()
    assert z[3] < 3


def test_coincidence_flags():
    peaks = {1: np.array([1.0, 2.0]), 2: np.array([1.005, 3.0]), 3: np.array([0.998, 5.0])}
    f = coincident_in_all_areas(peaks)
    assert f[1].tolist() == [True, False]
    assert f[2].tolist() == [True, False]
