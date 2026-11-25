import numpy as np
import matplotlib.pyplot as plt
from publication import ROOT, AREAS


def raw_trial(mouse=1, window=1):
    """Stimulus-centred raw traces and spike times from recorded trials, no filtering."""
    with np.load(ROOT / f'data/excerpts/m{mouse:02d}.npz') as d:
        stim = d['trial_events_s'][window,1]
        start = d['first_lfp_sample'][window] / d['sample_rate_hz']
        n = d['lfp_v'].shape[-1]
        x = np.arange(n) / d['sample_rate_hz'] + (start - stim)
        fig, ax = plt.subplots(4,1,figsize=(6.75,4.25),sharex=True,layout='constrained')
        colors = AREAS
        for a in range(3):
            ax[a].plot(x,1e6*d['lfp_v'][window,a,1],lw=.55,color=colors[a])
            ax[a].set_ylabel(f'Area {a+1}\nµV')
        ids = d['cluster_id']
        order = np.argsort(d['area'],kind='stable')
        chosen = d['spike_window'] == window
        for row, idx in enumerate(order):
            mask = chosen & (d['spike_cluster'] == ids[idx])
            ax[3].plot(d['spike_s'][mask]-stim, np.full(mask.sum(),row),'|',ms=2.8,mew=.5,color=colors[d['area'][idx]-1])
        ax[3].set(ylabel='Sorted units',xlabel='Time from stimulus (s)',xlim=(x[0],x[-1]))
        for t, label in zip(d['trial_events_s'][window] - stim,['start','stim','outcome','end']):
            if x[0] <= t <= x[-1]:
                for axis in ax: axis.axvline(t,color='#525252',ls=':',lw=.65)
        events = ', '.join(f'{v:+.2f}' for v in d['trial_events_s'][window]-stim)
        fig.suptitle(f'Mouse {mouse} · trial row {d["trial_row"][window]} · mid-rank LFP and simultaneous spikes\n'
                     f'Start, stimulus, outcome, end relative to stimulus (s)   {events}',fontsize=8.5)
        return fig
