import numpy as np
import pytest

from con2phys.phase import band_phase, ppc, spike_phases

FS = 500.0


def test_ppc_uniform_is_zero_and_locked_is_one():
    rng = np.random.default_rng(0)
    assert ppc(rng.uniform(-np.pi, np.pi, 20000)) == pytest.approx(0, abs=0.01)
    assert ppc(np.full(100, 0.7)) == pytest.approx(1.0)


def test_ppc_unbiased_by_count():
    """Unlike the mean resultant length, PPC of random phases does not grow for few spikes."""
    rng = np.random.default_rng(1)
    few = np.mean([ppc(rng.uniform(-np.pi, np.pi, 20)) for _ in range(2000)])
    assert few == pytest.approx(0, abs=0.01)


def test_ppc_von_mises_matches_theory():
    # For von Mises(kappa), PPC -> (I1(k)/I0(k))^2
    from scipy.special import i0, i1

    k = 1.0
    ph = np.random.default_rng(2).vonmises(0, k, 50000)
    assert ppc(ph) == pytest.approx((i1(k) / i0(k)) ** 2, abs=0.01)


def test_spikes_locked_to_theta_peak():
    t = np.arange(0, 60, 1 / FS)
    lfp = np.sin(2 * np.pi * 7 * t) + 0.2 * np.random.default_rng(3).standard_normal(len(t))
    phase = band_phase(lfp, (4, 10))
    peaks = (np.arange(10, 400) + 0.25) / 7  # sine peaks at quarter cycle
    ph = spike_phases(peaks, phase)
    assert ppc(ph) > 0.9
    assert np.angle(np.exp(1j * ph).mean()) == pytest.approx(0, abs=0.2)  # Hilbert phase 0 = peak
