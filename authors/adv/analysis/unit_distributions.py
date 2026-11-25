"""Describe the released unit sample without imposing an additional quality filter."""
from pathlib import Path
from contextlib import contextmanager
import csv
import hashlib
import json
import numpy as np
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/unit-distributions'
COLORS = ['#16605d', '#92502e', '#343434']
LINES = ['-', '--', ':']
STYLE_COMMIT = 'c14203a983e49e7926003b2dac9ffe45ec2e8ede'

@contextmanager
def figure_style():
    # CNSPlots line weights and editable vector fonts, adapted to this project's typography.
    with plt.rc_context({
        'font.family':'sans-serif', 'font.sans-serif':['Helvetica Neue','Helvetica','Arial','DejaVu Sans'],
        'font.size':8, 'axes.titlesize':9, 'axes.titleweight':'medium', 'axes.labelsize':8,
        'text.color':'black', 'axes.labelcolor':'black', 'xtick.color':'black', 'ytick.color':'black',
        'axes.linewidth':.5, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':False,
        'xtick.labelsize':7, 'ytick.labelsize':7, 'xtick.major.width':.6, 'ytick.major.width':.6,
        'legend.fontsize':7, 'legend.frameon':False, 'svg.fonttype':'none', 'pdf.fonttype':42,
        'figure.facecolor':'white', 'savefig.facecolor':'white', 'savefig.dpi':220,
    }):
        yield

def unit_data(mouse):
    with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz') as f:
        data = {k:f[k] for k in ['brain_area','cluster_id','waveform_mean','spike_times_index','n_samples']}
        spikes = f['spike_times']
    duration = data['n_samples'].item()/500
    ends = data['spike_times_index'].astype(int)
    starts = np.r_[0,ends[:-1]]
    counts = np.array([np.searchsorted(spikes[l:r],duration)-np.searchsorted(spikes[l:r],0)
                       for l,r in zip(starts,ends)])
    waveform = data['waveform_mean'].astype(float)
    waveform -= np.median(waveform[:,:15],axis=1)[:,None]
    return data, counts/duration, counts, duration, waveform

def write_csv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def build_tables():
    rows=[]; per_mouse=[]
    for mouse in range(1,19):
        data,rates,counts,duration,waveforms=unit_data(mouse)
        reference=json.loads((ROOT/'results'/f'm{mouse:02d}.json').read_text())
        for i,(area,cluster,rate,count) in enumerate(zip(data['brain_area'],data['cluster_id'],rates,counts)):
            rows.append(dict(mouse=mouse,area=int(area),cluster_id=int(cluster),spikes_in_clock=int(count),
                             recording_s=duration,firing_rate_hz=float(rate),
                             trough_uv=float(np.min(waveforms[i])*1e6),
                             peak_to_peak_uv=float(np.ptp(waveforms[i])*1e6),quality_label='unspecified',best_channel_id='unavailable'))
        for area in range(1,4):
            values=rates[data['brain_area']==area]
            assert np.isclose(values.mean(),reference['q']['1'][area-1])
            q1,q3=np.percentile(values,[25,75])
            per_mouse.append(dict(mouse=mouse,area=area,units=len(values),mean_hz=float(values.mean()),
                                  median_hz=float(np.median(values)),q25_hz=float(q1),q75_hz=float(q3),
                                  min_hz=float(values.min()),max_hz=float(values.max())))
    assert len(rows)==1449 and len(per_mouse)==54
    area_rows=[]
    for area in range(1,4):
        values=np.array([r['firing_rate_hz'] for r in rows if r['area']==area])
        mouse_means=np.array([r['mean_hz'] for r in per_mouse if r['area']==area])
        q1,q3=np.percentile(values,[25,75])
        area_rows.append(dict(area=area,units=len(values),pooled_unit_mean_hz=float(values.mean()),
                              pooled_unit_median_hz=float(np.median(values)),q25_hz=float(q1),q75_hz=float(q3),
                              equal_mouse_mean_hz=float(mouse_means.mean()),min_hz=float(values.min()),max_hz=float(values.max())))
    write_csv('unit_firing_rates.csv',rows);write_csv('mouse_area_summary.csv',per_mouse);write_csv('area_summary.csv',area_rows)
    return rows,per_mouse,area_rows

def save(fig,stem,caption,source_files):
    outputs=[]
    for suffix in ['png','svg','pdf']:
        target=OUT/f'{stem}.{suffix}'
        fig.savefig(target,bbox_inches='tight',pad_inches=.06)
        outputs.append(target)
    plt.close(fig)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest=dict(figure=stem,caption=caption,style_source_commit=STYLE_COMMIT,
                  style_overrides='Helvetica Neue, black text, existing area palette; figure width 6.75 inches',
                  plot_script_sha256=sha(__file__),source_data={p.name:sha(p) for p in source_files},
                  outputs={p.name:sha(p) for p in outputs},unit_inclusion='all released units',extra_qc_filter=False)
    (OUT/f'{stem}_manifest.json').write_text(json.dumps(manifest,indent=2))

def ecdf(ax,values,area,label=None):
    x=np.sort(np.asarray(values));y=np.arange(1,len(x)+1)/len(x)
    ax.step(x,y,where='post',color=COLORS[area-1],ls=LINES[area-1],lw=1.45,label=label)

def overview(rows,mouse_summary,area_summary):
    fig,axes=plt.subplots(1,2,figsize=(6.75,2.9),layout='constrained')
    for area in range(1,4):
        values=[r['firing_rate_hz'] for r in rows if r['area']==area]
        ecdf(axes[0],values,area,label=f'Area {area} (n={len(values)})')
    axes[0].set(xscale='log',xlim=(.06,85),ylim=(0,1.015),xlabel='Whole-recording firing rate (Hz)',
                ylabel='Fraction of units at or below rate',title='a  Distribution of released units',yticks=[0,.25,.5,.75,1])
    axes[0].legend(loc='lower right',handlelength=2.4)
    by_mouse=np.array([[r['mean_hz'] for r in mouse_summary if r['mouse']==m] for m in range(1,19)])
    for line in by_mouse:axes[1].plot([1,2,3],line,c='#b9bfbd',lw=.6,zorder=1)
    for a in range(3):
        axes[1].scatter(np.full(18,a+1),by_mouse[:,a],color=COLORS[a],s=11,marker=['o','s','^'][a],zorder=2)
        axes[1].scatter(a+1,by_mouse[:,a].mean(),color='black',s=40,marker='D',zorder=3)
    axes[1].set(xticks=[1,2,3],xticklabels=['Area 1','Area 2','Area 3'],ylabel='Mouse mean firing rate (Hz)',
                title='b  Each mouse contributes one mean',xlim=(.65,3.35))
    axes[1].legend(handles=[Line2D([],[],marker='D',color='black',ls='',markersize=4,label='Mean of 18 mouse means')],loc='upper right')
    save(fig,'firing_rates_by_area',
         'Left, empirical cumulative distributions of all released units. Right, one mean per mouse and area, paired within mouse; black diamonds show the Q1 equal-mouse averages. No additional quality filter. Log x axis on the left; all rates are positive.',
         [OUT/'unit_firing_rates.csv',OUT/'mouse_area_summary.csv'])

def mouse_panels(rows,start):
    fig,axes=plt.subplots(3,3,figsize=(6.75,5.7),layout='constrained',sharex=True,sharey=True)
    for mouse,ax in zip(range(start,start+9),axes.flat):
        counts=[]
        for area in range(1,4):
            values=[r['firing_rate_hz'] for r in rows if r['mouse']==mouse and r['area']==area]
            counts.append(len(values));ecdf(ax,values,area)
        ax.set(xscale='log',xlim=(.06,85),ylim=(0,1.02),yticks=[0,.5,1],
               title=f'Mouse {mouse:02d}   n={counts[0]}/{counts[1]}/{counts[2]}')
        ax.set_xticks([.1,1,10],['0.1','1','10'])
    for ax in axes[-1]:ax.set_xlabel('Firing rate (Hz)')
    for ax in axes[:,0]:ax.set_ylabel('Fraction of units')
    fig.legend(handles=[Line2D([],[],c=COLORS[a-1],ls=LINES[a-1],lw=1.5,label=f'Area {a}') for a in (1,2,3)],
               loc='outside upper center',ncols=3)
    save(fig,f'firing_rates_mice_{start:02d}_{start+8:02d}',
         f'Mice {start} to {start+8}. Each curve is the unit-level empirical cumulative firing-rate distribution within an area. Titles give counts in Area 1/2/3 order. Identical log-rate and cumulative-fraction axes across all mice.',
         [OUT/'unit_firing_rates.csv'])

def waveform_panels(mouse):
    data,rates,counts,duration,waves=unit_data(mouse)
    raw=waves*1e6
    amplitude=np.max(np.abs(waves),axis=1)
    normalized=waves/np.where(amplitude>0,amplitude,1)[:,None]
    time=np.arange(128)/30
    fig,axes=plt.subplots(2,3,figsize=(6.75,4.1),layout='constrained',sharex=True,sharey='row')
    source=[]
    for a in (1,2,3):
        idx=np.flatnonzero(data['brain_area']==a)
        for row,values in enumerate([raw,normalized]):
            ax=axes[row,a-1]
            ax.plot(time,values[idx].T,color=COLORS[a-1],alpha=.25,lw=.55)
            ax.plot(time,np.median(values[idx],axis=0),color='black',lw=1.5,label='Pointwise median')
            ax.axhline(0,color='#b4b8b5',lw=.5,zorder=0)
            if row==0:ax.set_title(f'Area {a} (n={len(idx)})')
            if row==1:ax.set_xlabel('Time within stored template (ms)')
        for i in idx:
            for k in range(128):
                source.append(dict(mouse=mouse,area=a,cluster_id=int(data['cluster_id'][i]),sample=k,time_ms=time[k],baseline_centered_uv=raw[i,k],normalized_voltage=normalized[i,k]))
    axes[0,0].set_ylabel('Mean waveform voltage (µV)')
    axes[1,0].set(ylabel='Voltage / max |voltage|',ylim=(-1.1,1.1),xlim=(0,127/30))
    axes[0,-1].legend(loc='upper right',fontsize=6)
    write_csv(f'waveforms_mouse_{mouse:02d}_plot_data.csv',source)
    save(fig,f'waveforms_mouse_{mouse:02d}',
         f'Mouse {mouse}. Each colored line is a supplied unit-average waveform from that unit\'s own best detection channel. Top, baseline-centered amplitude in microvolts; bottom, each template divided by its own maximum absolute amplitude. Black is the pointwise median. Templates are 128 samples at 30 kHz. Physical channel IDs are unavailable. This shows average templates, not individual spike snippets.',
         [OUT/f'waveforms_mouse_{mouse:02d}_plot_data.csv'])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,mouse_summary,areas=build_tables()
    with figure_style():
        overview(rows,mouse_summary,areas)
        mouse_panels(rows,1);mouse_panels(rows,10)
        waveform_panels(1)
    print(json.dumps(areas,indent=2))
if __name__=='__main__':main()
