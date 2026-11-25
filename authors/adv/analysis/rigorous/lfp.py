"""Whole-session estimates computed from every released LFP channel."""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fields import FS, filt, ordinal

PAIRS = [(0, 1), (0, 2), (1, 2)]


def phase_scores(x, trains, duration, block_seconds=2):
    """Return all-spike PPC and PPC restricted to pairs from different blocks."""
    analytic = signal.hilbert(filt(x, 4, 10))
    phase = analytic / np.maximum(np.abs(analytic), np.finfo(np.float32).tiny)
    rows = []
    for t in trains:
        t = t[(t >= 1) & (t < duration - 1)]
        if len(t) < 50:
            continue
        ix = np.rint(t * FS).astype(int)
        v = phase[ix].astype(complex)
        block = (t // block_seconds).astype(int)
        count = np.bincount(block)
        total = np.bincount(block, v.real) + 1j * np.bincount(block, v.imag)
        unrestricted = (abs(v.sum())**2 - len(v)) / (len(v) * (len(v) - 1))
        eligible = len(v)**2 - count @ count
        if eligible > 0:
            between = (abs(v.sum())**2 - np.vdot(total, total).real) / eligible
            rows.append([unrestricted, between])
    return np.mean(rows, axis=0).tolist() if rows else [None, None]


def fourier_blocks(x):
    n = 2 * FS
    windows = x[:len(x) // n * n].reshape(-1, n)
    taper = signal.windows.hann(n, sym=False)
    return np.fft.rfft((windows - windows.mean(axis=1, keepdims=True)) * taper)


def pair_spectra(x, y):
    cross = x.conj() * y
    norm = np.sqrt(np.mean(abs(x)**2, axis=0) * np.mean(abs(y)**2, axis=0))
    coh = np.divide(cross.mean(0), norm, out=np.zeros_like(norm, dtype=complex), where=norm > 0)
    im = cross.imag
    bias = (im**2).sum(0)
    num = im.sum(0)**2 - bias
    den = abs(im).sum(0)**2 - bias
    resolved = np.mean(abs(im), axis=0) > 32*np.finfo(im.dtype).eps*norm
    wpli = np.divide(num, den, out=np.zeros_like(num), where=(den > 0) & resolved)
    return np.stack([wpli, abs(coh.imag), abs(coh)**2])


def phase_scramble(x, rng):
    amplitudes = np.abs(np.fft.rfft(x))
    phase = rng.uniform(0, 2 * np.pi, len(amplitudes))
    phase[0] = 0
    if len(x) % 2 == 0:
        phase[-1] = 0
    return np.fft.irfft(amplitudes * np.exp(1j * phase), n=len(x))


def extract(source, mouse, local_units=None):
    rng = np.random.default_rng(6000 + mouse)
    full = local_units is None
    region_spectra, spectral_power, phase, entropy, slopes, groups = [], [], [], [], [], []
    surrogate = []
    with h5py.File(source) if full else np.load(source) as h:
        if full:
            unit = h['units']
            times, ends, area = (unit[k][:] for k in ('spike_times', 'spike_times_index', 'brain_area'))
            start, end = (h['intervals/trials'][k][:] for k in ('stim_start', 'stop_time'))
            start_clock = h['intervals/trials/start_time'][:]
            outcome_clock = h['intervals/trials/outcome'][:]
        else:
            with np.load(local_units) as unit:
                times, ends, area = (unit[k] for k in ('spike_times', 'spike_times_index', 'brain_area'))
                start, end = (unit[k] for k in ('stim_start', 'stop_time'))
                start_clock, outcome_clock = (unit[k] for k in ('start_time', 'outcome'))
        trains = np.split(times, ends[:-1])
        for a in (1, 2, 3):
            if full:
                elec = h[f'processing/ecephys/LFP/lfp_area_{a}']
                assert elec['starting_time'][()] == 0 and elec['starting_time'].attrs['rate'] == FS
                data = elec['data']
                assert data.attrs['unit'] == 'volts' and data.attrs['conversion'] == 1 and data.attrs['offset'] == 0
                n, nch = data.shape
            else:
                n, nch = len(h[f'a{a}c0']), 3
            duration = n / FS
            keep = (start_clock >= 0) & (start > start_clock) & (outcome_clock > start) & (end > outcome_clock) & (end <= duration)
            lo, hi = start[keep], end[keep]
            local = [trains[i] for i in np.flatnonzero(area == a)]
            by_p, by_l, by_e, by_s, depths = [], [], [], [], []
            for columns in np.array_split(np.arange(nch), 3):
                depth_sum = np.zeros(n, np.float64)
                for c in columns:
                    x = np.asarray(data[:, c] if full else h[f'a{a}c{c}'], dtype=np.float32)
                    if not np.isfinite(x).all():
                        raise ValueError(f'mouse {mouse}, area {a}, channel {c}: nonfinite voltage')
                    depth_sum += x
                    f, psd = signal.welch(x, fs=FS, nperseg=4 * FS, noverlap=2 * FS)
                    band = (f >= 1) & (f <= 100)
                    clean = band & (abs(f - 50) > 1) & (abs(f - 60) > 1)
                    high = (f >= 30) & (f <= 70) & (abs(f - 50) > 2) & (abs(f - 60) > 2) & (psd > 0)
                    by_p.append([((psd[band][:-1] + psd[band][1:]).sum() * .125), psd[clean].sum() * .25])
                    by_s.append(np.polyfit(np.log10(f[high]), np.log10(psd[high]), 1)[0])
                    by_l.append(phase_scores(x, local, duration))
                    by_e.append([list(ordinal(x, lo, hi, delay)) for delay in [1, 2, 4, 8]])
                    if c == nch // 2:
                        shuffled = phase_scramble(x, rng)
                        surrogate.append([ordinal(x,lo,hi,d)[0] - ordinal(shuffled,lo,hi,d)[0] for d in [1,2,4,8]])
                    depths.append(psd[::4].tolist())
                groups.append(fourier_blocks(depth_sum / len(columns)))
            spectral_power.append(by_p)
            region_spectra.append(np.mean(depths, axis=0).tolist())
            phase.append(by_l)
            entropy.append(by_e)
            slopes.append(by_s)
    by_pair = []
    for i, j in PAIRS:
        profiles = np.stack([pair_spectra(groups[3*i+a], groups[3*j+b]) for a in range(3) for b in range(3)])
        f_conn = np.arange(profiles.shape[-1]) / 2
        bands = [(4, 8), (8, 15), (15, 30), (4, 30)]
        band_values = [profiles[..., (f_conn >= l) & (f_conn < r)].mean(-1).tolist() for l, r in bands]
        by_pair.append(dict(depth_pairs=band_values, profile=profiles.mean(0).tolist()))
    return dict(mouse=mouse, all_channels=full, samples=n, frequency_hz=f[::4].tolist(),
                power=spectral_power, spectrum=region_spectra, connectivity=by_pair,
                phase=phase, entropy=entropy, slope=slopes, entropy_minus_surrogate=surrogate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mouse', type=int)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--local-units', type=Path)
    args = parser.parse_args()
    result = extract(args.source, args.mouse, args.local_units)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(args.output)
    print('mouse', args.mouse, 'channels', [len(r) for r in result['power']], 'samples', result['samples'], flush=True)
