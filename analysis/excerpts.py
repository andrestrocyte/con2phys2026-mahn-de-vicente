"""Export three six-second windows per recording from the pinned AdV input arrays."""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FS = 500


def export(source, mouse):
    name = f'm{mouse:02d}'
    with np.load(source / f'{name}.npz') as units, np.load(source / f'{name}_lfp.npz') as fields:
        clock = np.column_stack([units[k] for k in ('start_time', 'stim_start', 'outcome', 'stop_time')])
        duration = units['n_samples'].item() / FS
        eligible = np.flatnonzero(np.isfinite(clock).all(1) & (np.diff(clock, axis=1) > 0).all(1)
                                  & (clock[:, 0] >= 0) & (clock[:, -1] <= duration)
                                  & (clock[:, 1] >= 2) & (clock[:, 1] < duration - 4))
        # Sample trial position, never voltage, event density or classifier performance.
        rows = eligible[[0, len(eligible) // 2, -1]]
        starts = np.floor(clock[rows, 1] * FS).astype(int) - 2 * FS
        channels = units['channels'][:, 1:]
        voltage = np.empty((3, 3, 3, 6 * FS), np.float32)
        for a in range(3):
            for rank in range(3):
                signal = fields[f'a{a + 1}c{rank}']
                voltage[:, a, rank] = np.stack([signal[k:k + 6 * FS] for k in starts])
        times, clusters, window = [], [], []
        trains = np.split(units['spike_times'], units['spike_times_index'][:-1])
        for w, k in enumerate(starts):
            for cid, train in zip(units['cluster_id'], trains):
                spikes = train[np.searchsorted(train, k / FS):np.searchsorted(train, (k + 6 * FS) / FS)]
                times.extend(spikes)
                clusters.extend([cid] * len(spikes))
                window.extend([w] * len(spikes))
        np.savez_compressed(ROOT / 'data/excerpts' / f'{name}.npz',
                            trial_row=rows, trial_events_s=clock[rows], first_lfp_sample=starts,
                            sample_rate_hz=FS, channel_column=channels, lfp_v=voltage,
                            cluster_id=units['cluster_id'], area=units['brain_area'],
                            mean_waveform_v=units['waveform_mean'], waveform_hz=30000,
                            whole_session_counts=np.array([len(t) for t in trains]),
                            before_clock=np.array([np.searchsorted(t, 0.) for t in trains]),
                            after_clock=np.array([len(t) - np.searchsorted(t, duration) for t in trains]),
                            spike_s=np.asarray(times), spike_cluster=np.asarray(clusters),
                            spike_window=np.asarray(window, dtype=np.uint8))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='AdV source/derived_inputs directory')
    args = parser.parse_args()
    for mouse_id in range(1, 19):
        export(args.source, mouse_id)
