"""Render the walkthrough GIFs and seekable videos from the checked-in recordings."""
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from publication import AREAS, GRAY, INK, ROOT, use_style

DEST = ROOT / 'docs/movies'
FPS = 2
META = {
    'q12-segments': (12, 'Slide a 200 ms window through each segment', 'Recorded spikes   ›   move the window   ›   decode C on held-out trials'),
    'q12-outcome': (12, 'Follow the window across outcome', 'Align spikes to outcome   ›   move 25 ms   ›   read balanced recall'),
    'q01-rate': (1, 'Turn a spike train into a firing rate', 'Select a unit   ›   count spikes   ›   divide by seconds observed'),
    'q02-power': (2, 'Add up power across frequencies', 'Estimate the spectrum   ›   include more frequencies   ›   sum their power'),
    'q07-width': (7, 'Move the narrow-waveform cutoff', 'Measure spike width   ›   set a cutoff   ›   count the units below it'),
    'q13-dimensions': (13, 'See how variation spreads across dimensions', 'Count spikes   ›   standardize each unit   ›   rank population dimensions'),
    'q15-patterns': (15, 'Read a voltage pattern from five samples', 'Take five samples   ›   rank their voltages   ›   build a pattern count'),
}
SUM = pd.read_csv(ROOT/'data/q12_rolling_summary.csv')
EXAMPLE = ROOT/'authors/adv/output/jupyter-notebook/rigorous/figures'


def saved(q):
    path = next(EXAMPLE.glob(f'q{q:02d}_mouse01*_plot_data.npz'))
    with np.load(path) as data:
        return dict(data)


def trial():
    with np.load(ROOT/'data/excerpts/m01.npz') as data:
        return dict(data)


def limits(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc='left', fontsize=10, fontweight='bold', pad=8)


def raster(ax, d, origin, span):
    mask = d['spike_window']==1
    t = d['spike_s'][mask] - origin
    clusters = d['spike_cluster'][mask]
    order = np.argsort(d['area'],kind='stable')
    for j, idx in enumerate(order):
        hits = t[(clusters==d['cluster_id'][idx]) & (t>=span[0]) & (t<=span[1])]
        ax.vlines(hits,j-.4,j+.4,color=AREAS[d['area'][idx]-1],linewidth=.7)
    ax.set(xlim=span,ylim=(-1,len(order)))
    ax.axvline(0,color=GRAY,lw=.8,ls=':')


def decoding(axes, i, cross):
    a,b=axes
    d=trial()
    events=d['trial_events_s'][1]
    origin=events[2] if cross else events[1]
    events=events-origin
    span=(-.23,.23) if cross else (events[0]-.04,events[-1]+.04)
    raster(a,d,origin,span)
    limits(a,'Seconds from outcome' if cross else 'Seconds from stimulus','Recorded units','Mouse 1 · trial row 203')
    axis='outcome' if cross else 'relative'
    rows=SUM[SUM.axis==axis]
    position=sorted(rows.position.unique())[i]
    if cross:
        start=(position-100)/1000
        a.axvspan(start,start+.2,color='#e8ac48',alpha=.34)
        series=[('Across outcome',AREAS[0])]
        b.axvline(0,color=GRAY,ls=':',lw=.8)
        note=f'Window from {position-100:+d} to {position+100:+d} ms. Interior windows include spikes from both sides of outcome.'
    else:
        series=list(zip(['Trial start to stimulus','Stimulus to outcome','Outcome to trial end'],AREAS))
        for j,(_,color) in enumerate(series):
            start=events[j]+position/100*(events[j+1]-events[j]-.2)
            a.axvspan(start,start+.2,color=color,alpha=.28)
            a.axvline(events[j+1],lw=.7,ls=':',color=GRAY)
        note=f'{position}% of the available travel in each segment. All windows stay 200 ms wide. The same 9,840 trials enter each point.'
    for label,color in series:
        s=rows[rows.label==label].sort_values('position')
        b.plot(s.position,s['mean'],color=color,alpha=.22,lw=1)
        upto=s[s.position<=position]
        b.plot(upto.position,upto['mean'],color=color,lw=2,label=label)
        point=upto.iloc[-1]
        b.vlines(position,point.low95,point.high95,color=color,lw=1)
        b.plot(position,point['mean'],'o',color=color,ms=6)
    limits(b,'Window center from outcome (ms)' if cross else 'Window position in segment (%)',
           'Balanced recall (%)','Held-out decoding · 18 mice')
    b.set_ylim(38 if not cross else 54,82)
    if not cross:b.legend(fontsize=6.8,loc='upper left',frameon=False)
    return note


def rate(axes,i):
    a,b=axes; d=trial()
    start=d['first_lfp_sample'][1]/d['sample_rate_hz']
    uid=d['cluster_id'][0]
    spikes=np.sort(d['spike_s'][(d['spike_window']==1)&(d['spike_cluster']==uid)]-start)
    times=np.arange(1,13)*.5
    counts=np.searchsorted(spikes,times,side='left')
    t=times[i]
    a.vlines(spikes,0,1,color=GRAY)
    a.axvspan(0,t,color=AREAS[0],alpha=.15)
    a.vlines(spikes[spikes<t],0,1,color=AREAS[0])
    a.set(xlim=(0,6),ylim=(-.3,1.3),yticks=[])
    limits(a,'Seconds from excerpt start','','Mouse 1 · unit '+str(uid))
    b.plot(times[:i+1],counts[:i+1]/times[:i+1],'.-',color=AREAS[0])
    b.set(xlim=(0,6.2),ylim=(0,max(1,(counts/times).max())*1.2))
    limits(b,'Seconds observed','Cumulative rate (Hz)','Count divided by elapsed time')
    return f'{counts[i]} spikes in {t:.1f} s gives {counts[i]/t:.2f} Hz. Q1 applies this calculation to each unit over its full recording.'


def power(axes,i):
    a,b=axes; data=saved(2); cutoff=[1,5,10,15,20,30,40,50,60,70,80,90,100][i]
    totals=[]; all_totals=[]
    for j,color in enumerate(AREAS,1):
        freq,p=data[f'panel2_line{j}'].T
        band=(freq>=1)&(freq<=100)
        f,y=freq[band],p[band]; keep=f<=cutoff
        a.plot(f,y,color=color,lw=1,label=f'Area {j}')
        a.plot(f[keep],y[keep],color=color,lw=2.6)
        totals.append(y[keep].sum()*(f[1]-f[0]));all_totals.append(y.sum()*(f[1]-f[0]))
    a.axvline(cutoff,color=GRAY,ls=':')
    a.set_yscale('log')
    limits(a,'Frequency (Hz)','Power density (µV²/Hz)','Mouse 1 · mean contact spectra')
    b.bar(['Area 1','Area 2','Area 3'],totals,color=AREAS,width=.55)
    b.set_ylim(0,max(all_totals)*1.1)
    limits(b,'','Cumulative power (µV²)','Sum of frequency bins included')
    return f'Bins from 1 to {cutoff} Hz are included. These are the released-contact spectra. The form reports the clean-contact estimate.'


def width(axes,i):
    a,b=axes; data=saved(7)
    cutoff=np.linspace(.20,.55,15)[i]
    for j,color in enumerate(AREAS):
        for k in range(4):
            x,y=data[f'panel1_line{1+4*j+k}'].T
            a.plot(x,y,color=color,alpha=.8,lw=.9)
        widths=data[f'panel2_line{j+1}'][:,0]
        count=(widths<=cutoff).sum()
        b.bar(j,100*count/len(widths),color=color,width=.55)
        b.text(j,100*count/len(widths)+2,f'{count}/{len(widths)}',ha='center',fontsize=9)
    a.axvspan(0,cutoff,color='#c6cbd0',alpha=.32)
    a.axvline(cutoff,color=INK,ls='--',lw=1)
    a.set_xlim(-.35,.95)
    limits(a,'Time from trough (ms)','Normalized voltage','Four recorded templates per area')
    b.set(xticks=range(3),xticklabels=['Area 1','Area 2','Area 3'],ylim=(0,108))
    limits(b,'','Units below cutoff (%)','All classifiable units · mouse 1')
    return f'Width cutoff {cutoff:.3f} ms. The denominator is the number of classifiable units in that area. The main width check uses 0.350 ms.'


def dimensions(axes,i):
    a,b=axes; data=saved(13)
    matrix=data['panel1_image1']
    a.imshow(matrix,aspect='auto',cmap='Blues',interpolation='nearest')
    limits(a,'Successive 100 ms bins','Unit','Area 1 · first 70 eligible bins')
    for j,color in enumerate(AREAS,1):
        ranks,v=data[f'panel2_line{j}'].T
        cum=np.cumsum(v)*100
        b.plot(ranks,cum,alpha=.22,color=color)
        b.plot(ranks[:i+1],cum[:i+1],'.-',color=color,label=f'Area {j}')
        b.scatter(ranks[i],cum[i],s=18,color=color)
    b.set(ylim=(0,105),xticks=ranks)
    b.legend(fontsize=7,frameon=False)
    limits(b,'Number of leading dimensions','Variance captured (%)','Mouse 1 · all eligible bins')
    return f'Keep the first {i+1} of 7 dimensions. A slower rise means variation is spread across more directions. The heatmap is a short excerpt.'


def patterns(axes,i):
    a,b=axes; d=trial()
    fs=int(d['sample_rate_hz'])
    stim=d['trial_events_s'][1,1]
    origin=d['first_lfp_sample'][1]/fs
    idx=round((stim-origin)*fs)
    signal=d['lfp_v'][1,0,1,idx:idx+100]*1e6
    t=np.arange(len(signal))*1000/fs
    indices=i*3+np.arange(5)*2
    vals=signal[indices]
    a.plot(t,signal,color=GRAY,lw=1)
    a.plot(t[indices],vals,'o',color=AREAS[0],ms=4)
    limits(a,'Time after stimulus (ms)','Local field (µV)','Mouse 1 · Area 1 middle contact')
    rank=np.searchsorted(np.sort(vals),vals)+1
    b.plot(range(1,6),rank,'o-',color=AREAS[0])
    b.set(xticks=range(1,6),yticks=range(1,6),xlim=(.7,5.3),ylim=(.6,5.4))
    limits(b,'Sample in time order','Voltage rank (1 = lowest)','Rank the five marked samples')
    if len(np.unique(vals))<5:return 'Two samples have equal voltage. This window is excluded from the ordinal entropy calculation.'
    return '   ›   '.join(map(str,rank))+'. We count how often each ordering occurs across eligible windows to estimate entropy.'


DRAW = {'q12-segments': (11,lambda ax,i:decoding(ax,i,False)), 'q12-outcome':(9,lambda ax,i:decoding(ax,i,True)),
        'q01-rate':(12,rate),'q02-power':(13,power),'q07-width':(15,width),'q13-dimensions':(7,dimensions),
        'q15-patterns':(23,patterns)}


def render(key):
    n,draw=DRAW[key]; q,title,flow=META[key]
    frames=[]
    for i in range(n):
        fig,axes=plt.subplots(1,2,figsize=(9,4.8),dpi=110)
        fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.72,wspace=.34)
        fig.text(.05,.92,f'Q{q}   {title}',fontsize=15,weight='bold',color=INK)
        fig.text(.05,.842,flow,fontsize=10,color=GRAY)
        note=draw(axes,i)
        fig.text(.05,.055,note,fontsize=8,color=INK)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
        plt.close(fig)
    frames[0].save(DEST/f'{key}.gif',save_all=True,append_images=frames[1:],loop=0,
                   duration=[500]*(n-1)+[1750],optimize=True,disposal=1)
    w,h=frames[0].size
    subprocess.run(['ffmpeg','-xerror','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
                    '-video_size',f'{w}x{h}','-framerate',str(FPS),'-i','-','-c:v','libx264','-crf','19',
                    '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-movflags','+faststart',str(DEST/f'{key}.mp4')],
                   input=b''.join(f.tobytes() for f in frames),check=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip',nargs='?',choices=list(META))
    clip=parser.parse_args().clip
    use_style()
    DEST.mkdir(parents=True,exist_ok=True)
    for key in [clip] if clip else META:
        render(key)
        print(key,flush=True)
