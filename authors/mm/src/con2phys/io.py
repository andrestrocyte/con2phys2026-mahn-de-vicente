"""Loading the CON²PHYS dataset (.npy version).

Layout: <root>/<mouse>/<mouse>/{brain_area,clusters,spikes,waveforms,lfp_1,lfp_2,lfp_3}.npy
plus trial_data.csv. All arrays are plain numeric except brain_area.npy, which is a
pickled dict of arrays. We never call np.load(allow_pickle=True) on downloaded files:
pickles can run code, so object arrays go through an unpickler that only allows the
numpy functions needed to rebuild arrays.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib import format as npf

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
LFP_FS = 500.0  # Hz
WAVEFORM_FS = 30_000.0  # Hz
MICE = tuple(range(1, 19))
AREAS = (1, 2, 3)
TRIAL_TIMES = ("trial_start", "stim_start", "outcome", "trial_end")

_ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global in data file: {module}.{name}")
        return super().find_class(module.replace("numpy.core", "numpy._core"), name)


def load_npy(path, mmap=True):
    """Load a .npy file; numeric arrays memory-mapped, object arrays safely unpickled."""
    with open(path, "rb") as fh:
        version = npf.read_magic(fh)
        read_header = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
        _, _, dtype = read_header(fh)
        if dtype.hasobject:
            return _NumpyOnlyUnpickler(fh).load()
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def mouse_dir(mouse, root=DATA_ROOT):
    return Path(root) / str(mouse) / str(mouse)


@dataclass
class Mouse:
    """One recording. LFP arrays are memory-mapped, (channels x samples) at 500 Hz,
    channels ordered deep -> superficial within each area."""

    id: int
    units: pd.DataFrame  # cluster_id, area; row i matches waveforms[i]
    spike_times: np.ndarray  # s, all units
    spike_clusters: np.ndarray  # cluster_id of each spike
    waveforms: np.ndarray  # (n_units, 128) at 30 kHz
    lfp: dict  # area -> (n_channels, n_samples); with lfp="clean" only areas that passed the LFP screen
    trials: pd.DataFrame
    n_lfp_samples: int = 0  # recording length in LFP samples (also when an area's LFP is excluded)
    lfp_channels: dict = None  # area -> original channel indices kept (clean LFP), None for raw
    line_freqs: tuple = ()  # mains peaks notched in the clean LFP (Hz)
    lfp_kind: str = "raw"

    @property
    def valid_trials(self):
        """Trials with all four times present and in order (drops 12 broken rows
        in the dataset, see docs/data_notes.md)."""
        t = self.trials[list(TRIAL_TIMES)]
        ok = t.notna().all(axis=1) & (t.diff(axis=1).iloc[:, 1:] >= 0).all(axis=1)
        return self.trials[ok]

    @property
    def duration(self):
        """Recording length in s, from the LFP (n_lfp_samples; falls back to the LFP arrays when unset)."""
        n = self.n_lfp_samples or max((x.shape[-1] for x in (self.lfp or {}).values()), default=0)
        return n / LFP_FS

    def spikes_by_unit(self):
        """dict cluster_id -> sorted spike times (s)."""
        order = np.argsort(self.spike_clusters, kind="stable")
        ids, starts = np.unique(self.spike_clusters[order], return_index=True)
        chunks = np.split(np.asarray(self.spike_times)[order], starts[1:])
        return {int(i): np.sort(c) for i, c in zip(ids, chunks)}


def load_mouse(mouse, root=DATA_ROOT, lfp="raw"):
    """lfp="raw": LFP as provided. lfp="clean": the screened LFP written by
    con2phys.lfp_clean.write_clean (bad channels removed, each mouse's mains peaks notched; mouse 2
    and area 1 of mouse 13 excluded, so m.lfp may lack areas; decision 2026-11-10)."""
    import json

    d = mouse_dir(mouse, root)
    ba = load_npy(d / "brain_area.npy").item()
    units = pd.DataFrame({"cluster_id": ba["cluster_id"], "area": ba["brain_area"]}).astype(int)
    trials = pd.read_csv(d / "trial_data.csv")
    trials.columns = [c.strip().lower().replace(" ", "_") for c in trials.columns]
    raw = {a: load_npy(d / f"lfp_{a}.npy") for a in AREAS}
    n_samples = raw[1].shape[1]
    channels, line_freqs = None, ()
    if lfp == "clean":
        from con2phys.lfp_clean import clean_dir

        cd = clean_dir(mouse)
        meta = json.loads((cd / "meta.json").read_text())
        line_freqs = tuple(meta["line_freqs"])
        channels = {int(a): np.array(c, dtype=int) for a, c in meta["channels"].items()}
        lfp_arrays = {a: np.load(cd / f"lfp_{a}.npy", mmap_mode="r") for a in channels}
    elif lfp == "raw":
        lfp_arrays = raw
    else:
        raise ValueError(lfp)
    return Mouse(
        id=mouse,
        units=units,
        spike_times=load_npy(d / "spikes.npy"),
        spike_clusters=load_npy(d / "clusters.npy"),
        waveforms=load_npy(d / "waveforms.npy"),
        lfp=lfp_arrays,
        trials=trials,
        n_lfp_samples=n_samples,
        lfp_channels=channels,
        line_freqs=line_freqs,
        lfp_kind=lfp,
    )
