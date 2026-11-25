import numpy as np

from con2phys.lfp_quality import (artefact_epochs, epoch_rms, line_peaks, neighbour_correlation,
                                  neighbour_psd_deviation, parity_offset, robust_z, flag_channels)


def test_neighbour_psd_deviation_flags_odd_channel_not_gradient():
    f = np.linspace(1, 100, 200)
    depth = np.linspace(0, 0.5, 20)[:, None]  # smooth depth gradient: not bad
    rng = np.random.default_rng(0)
    gain = 0.03 * rng.standard_normal((20, 1))  # channel-to-channel gain differences
    log_psd = -np.log10(f)[None, :] + depth + gain + 0.02 * rng.standard_normal((20, 200))
    log_psd[7] += 0.5  # one bad channel
    d = neighbour_psd_deviation(log_psd)
    assert np.argmax(d) == 7
    _, z, flags = flag_channels(log_psd)
    assert np.flatnonzero(flags).tolist() == [7]


def test_neighbour_correlation_low_for_noise_channel():
    rng = np.random.default_rng(0)
    common = rng.standard_normal(5000)
    x = common + 0.1 * rng.standard_normal((10, 5000))
    x[4] = rng.standard_normal(5000)
    r = neighbour_correlation(x)
    assert r[4] < 0.2 and np.delete(r, 4).min() > 0.9


def test_parity_offset_detects_alternation():
    p = np.zeros((20, 5)) + np.linspace(0, 1, 20)[:, None]
    assert abs(parity_offset(p)) < 1e-9
    p[::2] += 0.3
    assert abs(parity_offset(p)) > 0.5


def test_line_peaks_finds_50hz():
    f = np.arange(0, 250.5, 0.5)
    psd = 1 / (f + 1)
    psd[f == 50] *= 10
    peaks = line_peaks(f, psd)
    assert [p[0] for p in peaks] == [50.0]
    assert peaks[0][1] > 9


def test_epoch_rms_and_artefacts():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 500 * 100))
    x[:, 500 * 30:500 * 31] *= 50
    rms = epoch_rms(x, fs=500, epoch_s=1)
    assert rms.shape == (4, 100)
    bad, _ = artefact_epochs(rms)
    assert np.flatnonzero(bad).tolist() == [30]


def test_notch_removes_line_keeps_rest():
    from con2phys.lfp_clean import near_line, notch

    fs = 500.0
    t = np.arange(0, 20, 1 / fs)
    sig = np.sin(2 * np.pi * 8 * t)
    y = notch(sig + 0.5 * np.sin(2 * np.pi * 60 * t), [60.0], fs)
    core = slice(1000, -1000)
    assert np.abs(y[core] - sig[core]).max() < 0.02
    assert near_line(np.array([57.5, 59.0, 61.5, 63.0]), [60.0]).tolist() == [False, True, True, False]
