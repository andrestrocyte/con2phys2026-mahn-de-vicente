import pickle
from fractions import Fraction

import numpy as np
import pytest

from con2phys.io import DATA_ROOT, LFP_FS, load_mouse, load_npy, mouse_dir


def test_numeric_array_is_memory_mapped(tmp_path):
    p = tmp_path / "x.npy"
    np.save(p, np.arange(10.0))
    out = load_npy(p)
    assert isinstance(out, np.memmap)
    assert out[3] == 3.0


def test_pickled_dict_of_arrays_loads(tmp_path):
    p = tmp_path / "brain_area.npy"
    d = {"cluster_id": np.array([4, 7], dtype=np.int32), "brain_area": np.array([1, 3], dtype=np.int32)}
    np.save(p, np.array(d, dtype=object), allow_pickle=True)
    out = load_npy(p).item()
    assert out["brain_area"].tolist() == [1, 3]


def test_other_pickled_objects_are_blocked(tmp_path):
    p = tmp_path / "evil.npy"
    np.save(p, np.array([Fraction(1, 3)], dtype=object), allow_pickle=True)
    with pytest.raises(pickle.UnpicklingError, match="blocked global"):
        load_npy(p)


@pytest.mark.skipif(not mouse_dir(1).exists(), reason="dataset not downloaded")
def test_real_mouse_1():
    m = load_mouse(1)
    assert len(m.units) == m.waveforms.shape[0] == 88
    assert set(m.units.area) == {1, 2, 3}
    assert m.spike_times.shape == m.spike_clusters.shape
    assert {m.lfp[a].shape[1] for a in (1, 2, 3)} == {1_675_486}
    assert m.duration == pytest.approx(1_675_486 / LFP_FS)
    spikes = m.spikes_by_unit()
    assert set(spikes) == set(m.units.cluster_id)
    assert sum(len(s) for s in spikes.values()) == len(m.spike_times)
    assert {"trial_start", "stim_start", "outcome", "trial_end", "variable_a"} <= set(m.trials.columns)
    # last row of mouse 1 has outcome > trial_end and is dropped
    assert len(m.valid_trials) == len(m.trials) - 1


@pytest.mark.skipif(not mouse_dir(3).exists(), reason="dataset not downloaded")
def test_valid_trials_drops_nan_rows():
    m = load_mouse(3)
    assert len(m.valid_trials) == len(m.trials) - 5
    assert m.valid_trials[["trial_start", "stim_start", "outcome", "trial_end"]].notna().all().all()
