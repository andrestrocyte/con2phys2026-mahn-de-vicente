import numpy as np
from scipy.signal import hilbert

from con2phys.complexity import binarize_median, normalized_lz, segment_amplitude


def test_segment_amplitude_matches_whole_signal_away_from_edges():
    rng = np.random.default_rng(0)
    t = np.arange(20000) / 500
    lfp = np.vstack([np.sin(2 * np.pi * 8 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.3 * t)), rng.normal(size=t.size)])
    whole = np.abs(hilbert(lfp - lfp.mean(axis=1, keepdims=True), axis=1))
    seg = segment_amplitude(lfp, np.array([0]), 8000, 8500, pad=500)
    assert seg.shape == (1, 500)
    assert np.allclose(seg[0], whole[0, 8000:8500], rtol=0.05, atol=0.02)


def test_segment_amplitude_clips_at_recording_edges():
    lfp = np.random.default_rng(1).normal(size=(3, 1000))
    assert segment_amplitude(lfp, np.array([0, 2]), 10, 900, pad=500).shape == (2, 890)


def test_normalized_lz_low_for_regular_high_for_random():
    rng = np.random.default_rng(2)
    regular = binarize_median(np.tile(np.sin(np.linspace(0, 20 * np.pi, 1000)), (5, 1)))
    noise = binarize_median(rng.normal(size=(5, 1000)))
    assert normalized_lz(regular, rng) < 0.3
    assert normalized_lz(noise, rng) > 0.9
