"""Inspect unchanged Q3 ripple candidates, raw LFP, and local released-unit spikes.

All figures are descriptive. A spike-count gate is not a test of cycle-level
synchrony, replay, intrinsic bursting, anatomical identity, or physiological HFOs.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
from fields import FS, filt, robust_z, ripple_events
from ripple_plot_style import cns_rcparams, CNSPLOTS_COMMIT

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/ripple-inspection'
COLORS=['#3C5488','#00A087','#E64B35']
LAGS=np.r_[-np.arange(.20,1,.05),np.arange(.20,1,.05)]
TABLES={}

def write_csv(name,rows):
 rows=list(rows)
 if not rows: return
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 TABLES[name]=rows

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def load(mouse=1):
 p=ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz'
 with np.load(p) as z:
  units=z['brain_area'];ids=z['cluster_id'];T=z['n_samples'].item()/FS
  trains=np.split(z['spike_times'],z['spike_times_index'][:-1])
 trains=[s[(s>=0)&(s<T)] for s in trains]
 ref=json.loads((ROOT/'results'/f'm{mouse:02d}.json').read_text())
 result=[];eventrows=[]
 with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}_lfp.npz') as z:
  for area in [1,2,3]:
   raw=z[f'a{area}c1'];band=filt(raw,120,200)
   env=robust_z(np.abs(signal.hilbert(band)))
   support=[robust_z(np.abs(signal.hilbert(filt(z[f'a{area}c{c}'],120,200)))) for c in [0,2]]
   events,relaxed,example=ripple_events(raw,support)
   events=np.array(events,dtype=int);times=events/FS
   local=[trains[i] for i in np.flatnonzero(units==area)]
   cluster=ids[units==area]
   pooled=np.sort(np.concatenate(local))
   def count(t): return np.searchsorted(pooled,t+.025)-np.searchsorted(pooled,t-.025)
   central=count(times);control=np.array([count(times+lag) for lag in LAGS])
   threshold=np.quantile(control,.9,axis=0);passed=central>threshold
   exposure=(T-2)/60
   np.testing.assert_allclose(len(times)/exposure,ref['q']['3'][area-1],rtol=1e-12)
   np.testing.assert_allclose(passed.sum()/exposure,ref['diagnostics']['ripple_with_spike_burst'][area-1],rtol=1e-12)
   # Reconstruct envelope boundaries using exactly the original 8 ms merge rule.
   edges=np.flatnonzero(np.diff((env>2).astype(np.int8),prepend=0,append=0)).reshape(-1,2)
   split=np.flatnonzero(edges[1:,0]-edges[:-1,1]>4)+1
   left=np.r_[edges[0,0],edges[split,0]];right=np.r_[edges[split-1,1],edges[-1,1]]
   bounds=[]
   for event in events:
    j=np.searchsorted(left,event,side='right')-1
    bounds.append([left[j]/FS,right[j]/FS])
   data=dict(mouse=mouse,area=area,raw=raw.astype(float)*1e6,band=band.astype(float)*1e6,
    env=env,events=events,times=times,central=central,control=control,threshold=threshold,
    passed=passed,trains=local,cluster=cluster,pooled=pooled,bounds=np.array(bounds),T=T)
   result.append(data)
   for j,time in enumerate(times):
    eventrows.append(dict(mouse=mouse,area=area,event=j,time_s=time,
     start_s=bounds[j][0],end_s=bounds[j][1],local_units=len(local),
     central_spikes=int(central[j]),control_mean=float(control[:,j].mean()),
     control_q90=float(threshold[j]),passes_local_increase=bool(passed[j]),envelope_peak_z=float(env[events[j]])))
   print(f'Area {area}: {len(times)} candidates, {passed.sum()} pass local-spike gate, {len(local)} units',flush=True)
 write_csv('all_mouse01_candidates.csv',eventrows)
 return result

def select(data):
 # Choose earliest passing/failing candidate, without selecting on visual appearance.
 return [int(np.flatnonzero(data['passed'])[0]),int(np.flatnonzero(~data['passed'])[0])]

def mark(ax,bounds,central=True):
 ax.axvspan(*bounds,color='#00A087',alpha=.10,lw=0)
 ax.axvline(0,color='#696969',ls=':',lw=.6)
 if central:
  for x in [-25,25]:ax.axvline(x,color='#a64c35',ls='--',lw=.55,alpha=.7)

def save(fig,stem,caption,tables):
 paths=[]
 for suffix in ['png','pdf','svg']:
  p=OUT/f'{stem}.{suffix}';fig.savefig(p,dpi=270,bbox_inches='tight',pad_inches=.07);paths.append(p)
 plt.close(fig)
 source=[ROOT/'source/derived_inputs/m01.npz',ROOT/'source/derived_inputs/m01_lfp.npz',ROOT/'analysis/fields.py']
 manifest=dict(figure=stem,caption=caption,style_commit=CNSPLOTS_COMMIT,
  font='Helvetica Neue, black labels',width_in=fig.get_figwidth(),height_in=fig.get_figheight(),
  data_tables={name:sha(OUT/name) for name in tables},source_sha256={p.name:sha(p) for p in source},
  plot_script_sha256=sha(__file__),outputs_sha256={p.name:sha(p) for p in paths},
  inclusion='All released units in the same anonymous area; no new quality filter',
  scope='Mouse 1, descriptive candidate inspection; no claim of anatomical or physiological ripple identity')
 (OUT/f'{stem}_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def example_figure(data):
 choices=select(data);fig,axs=plt.subplots(5,2,figsize=(6.75,8.8),layout='constrained',
  gridspec_kw={'height_ratios':[1,1,1.25,1.6,.95]},sharex='col')
 trace_rows=[];tf_rows=[];spike_rows=[];count_rows=[]
 raw_max=max(np.abs(data['raw'][k-125:k+126]-np.median(data['raw'][k-125:k+126])).max() for k in data['events'][choices])*1.08
 band_max=max(np.abs(data['band'][k-125:k+126]).max() for k in data['events'][choices])*1.08
 specs=[]
 for j in choices:
  k=data['events'][j];segment=data['raw'][k-300:k+301]
  f,tt,s=signal.spectrogram(segment,fs=FS,window='hann',nperseg=64,noverlap=60,
                            detrend='constant',scaling='density',mode='psd')
  db=10*np.log10(np.maximum(s,1e-20));specs.append((f,(tt-.6)*1000,db))
 values=np.concatenate([s[(f>=40)&(f<=240)].ravel() for f,tt,s in specs])
 vmin,vmax=np.percentile(values,[10,99.5])
 for col,j in enumerate(choices):
  k=data['events'][j];time=data['times'][j];indices=np.arange(k-125,k+126);ms=(indices-k)/FS*1000
  bounds=(data['bounds'][j]-time)*1000
  title='Passes spike-count gate' if data['passed'][j] else 'Fails spike-count gate'
  axs[0,col].set_title(f'{chr(97+col)}  {title}\nMouse 1 · Area 1 · {time:.3f} s',loc='left',pad=7)
  raw=data['raw'][indices]-np.median(data['raw'][indices]);bp=data['band'][indices]
  axs[0,col].plot(ms,raw,c='black',lw=.65);axs[0,col].set_ylim(-raw_max,raw_max)
  axs[0,col].set_ylabel('Raw LFP\n(µV, centered)')
  axs[1,col].plot(ms,bp,c=COLORS[1],lw=.7);axs[1,col].set_ylim(-band_max,band_max)
  axs[1,col].set_ylabel('120–200 Hz\nLFP (µV)')
  for ax in axs[:2,col]:mark(ax,bounds)
  f,tt,db=specs[col];mask=(f>=40)&(f<=240)
  image=axs[2,col].pcolormesh(tt,f[mask],db[mask],cmap='magma',vmin=vmin,vmax=vmax,shading='auto',rasterized=True)
  axs[2,col].axhline(120,c='white',ls='--',lw=.6);axs[2,col].axhline(200,c='white',ls='--',lw=.6)
  axs[2,col].set_ylabel('Raw-LFP\nfrequency (Hz)');axs[2,col].set_yticks([50,120,200])
  axs[2,col].axvline(0,c='white',ls=':',lw=.6)
  axs[2,col].text(.02,.93,'128 ms Hann · 7.8 Hz spacing',color='white',fontsize=6.5,transform=axs[2,col].transAxes,va='top')
  raster=[]
  for row,(cluster,train) in enumerate(zip(data['cluster'],data['trains'])):
   spikes=(train[(train>=time-.25)&(train<=time+.25)]-time)*1000;raster.append(spikes)
   for spike in spikes:spike_rows.append(dict(example=title,event_time_s=time,row=row,cluster_id=int(cluster),relative_ms=float(spike)))
  axs[3,col].eventplot(raster,lineoffsets=np.arange(len(raster)),linelengths=.8,linewidths=.5,colors='black')
  tick=np.arange(0,len(raster),15);axs[3,col].set_yticks(tick,data['cluster'][tick]);axs[3,col].set_ylim(-1,len(raster))
  axs[3,col].set_ylabel('Individual units\n(cluster ID)');mark(axs[3,col],bounds)
  ct=np.arange(-.25,.2501,.002);center=time+ct
  counts=np.searchsorted(data['pooled'],center+.025)-np.searchsorted(data['pooled'],center-.025)
  axs[4,col].plot(ct*1000,counts,c='black',lw=.85)
  axs[4,col].axhline(data['threshold'][j],c=COLORS[2],ls='--',lw=.8)
  axs[4,col].scatter([0],[data['central'][j]],c=COLORS[2],s=16,zorder=4)
  axs[4,col].set_ylabel('Spikes /\n50 ms window');axs[4,col].set_xlabel('Time from LFP envelope peak (ms)')
  axs[4,col].text(.98,.97,f'{data["central"][j]} spikes; cutoff {data["threshold"][j]:g}',
    transform=axs[4,col].transAxes,ha='right',va='top',fontsize=7)
  mark(axs[4,col],bounds)
  for ax in axs[:,col]:ax.set_xlim(-250,250);ax.set_xticks([-200,-100,0,100,200])
  for x,rv,bv in zip(ms,raw,bp):trace_rows.append(dict(example=title,event_time_s=time,relative_ms=x,raw_centered_uv=rv,ripple_band_uv=bv))
  for fi,freq in enumerate(f[mask]):
   for ti,tm in enumerate(tt):tf_rows.append(dict(example=title,relative_ms=tm,frequency_hz=freq,psd_db_uv2_per_hz=db[mask][fi,ti]))
  for x,count in zip(ct*1000,counts):count_rows.append(dict(example=title,relative_ms=x,spikes_per_50ms=int(count),control_q90=float(data['threshold'][j])))
 fig.colorbar(image,ax=axs[2,:],label='dB re 1 µV²/Hz',shrink=.9,pad=.02,aspect=22)
 for name,rows in [('example_traces.csv',trace_rows),('example_time_frequency.csv',tf_rows),('example_spikes.csv',spike_rows),('example_population_counts.csv',count_rows)]:write_csv(name,rows)
 save(fig,'raw_lfp_and_single_units',
  'Earliest passing and earliest failing LFP candidate in Mouse 1 Area 1, with all 59 released local units. Raw LFP is median-centered only; filtering is applied only in the separately labeled bandpass row. Spectrogram uses raw LFP (128 ms Hann, 8 ms step, no FFT zero padding), shared colors; dashed white lines bracket 120–200 Hz. Shading marks the envelope-defined LFP event. Vertical dashed rust lines delimit the ±25 ms spike-count window; horizontal rust lines mark the event-specific control-count 90th percentile. Event inclusion is unchanged. Examples are candidates, not confirmed physiological ripples.',
  ['example_traces.csv','example_time_frequency.csv','example_spikes.csv','example_population_counts.csv'])
 return choices

def criterion_figure(data,choices):
 fig,axs=plt.subplots(2,2,figsize=(6.75,4.8),layout='constrained',gridspec_kw={'height_ratios':[1,1]})
 rows=[];trace_rows=[]
 for col,j in enumerate(choices):
  time=data['times'][j];ct=np.arange(-1.1,1.1001,.002);centers=time+ct
  count=np.searchsorted(data['pooled'],centers+.025)-np.searchsorted(data['pooled'],centers-.025)
  for relative_ms,value in zip(ct*1000,count):
   trace_rows.append(dict(event_time_s=time,relative_ms=relative_ms,spikes_per_50ms=int(value)))
  for lag in LAGS:axs[0,col].axvspan((lag-.025)*1000,(lag+.025)*1000,color='#b5b9b7',alpha=.25,lw=0)
  axs[0,col].axvspan(-25,25,color=COLORS[2],alpha=.18,lw=0)
  axs[0,col].plot(ct*1000,count,c='black',lw=.6)
  axs[0,col].scatter([0],[data['central'][j]],c=COLORS[2],s=17,zorder=5)
  axs[0,col].set(xlabel='Time from candidate peak (ms)',ylabel='Spikes / 50 ms',xlim=(-1100,1100),
   title=f'{chr(97+col)}  {time:.3f} s: '+('passes' if data['passed'][j] else 'fails'))
  axs[0,col].set_xticks([-1000,-500,0,500,1000])
  controls=data['control'][:,j];threshold=data['threshold'][j];central=data['central'][j]
  bins=np.arange(min(controls.min(),central)-.5,max(controls.max(),central)+1.5)
  axs[1,col].hist(controls,bins=bins,color='#c5cac7',edgecolor='white',lw=.4)
  axs[1,col].axvline(threshold,c='black',ls='--',lw=.9,label=f'90th percentile = {threshold:g}')
  axs[1,col].axvline(central,c=COLORS[2],lw=1.5,label=f'Event count = {central}')
  axs[1,col].set(xlabel='Spikes in a control window',ylabel='Number of control windows')
  axs[1,col].legend(fontsize=6.5,loc='upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=1)
  for lag,value in zip(LAGS,controls):rows.append(dict(event_time_s=time,control_lag_s=lag,window_spikes=int(value),control_q90=threshold,central_spikes=int(central),passes=bool(data['passed'][j])))
 write_csv('local_control_windows.csv',rows)
 write_csv('local_control_count_traces.csv',trace_rows)
 save(fig,'what_local_increase_means',
  'The unchanged sensitivity gate compares the 50 ms pooled same-area spike count centered at the LFP peak with 32 local control counts. Control centers are −950,−900,…,−200 and +200,+250,…,+950 ms. Gray spans are controls, rust span is the tested ±25 ms interval. Pass requires strictly greater than the 90th percentile. The percentile is an operational cutoff, not a formal p-value, synchrony statistic, or a burst classification for each neuron. Top traces are overlapping rolling counts; the 32 sampled controls below are discrete 50 ms windows.',
  ['local_control_windows.csv','local_control_count_traces.csv'])

def population_figure(all_data):
 fig,axs=plt.subplots(3,3,figsize=(6.75,7.4),layout='constrained',gridspec_kw={'height_ratios':[1,1.5,1]})
 peth_rows=[];psd_rows=[]
 edges=np.linspace(-.5,.5,51);mid=(edges[:-1]+edges[1:])/2
 heatmaps=[];summaries=[]
 for data in all_data:
  times=data['times'];n=len(times);unit_counts=[];baseline=[]
  for cluster,train in zip(data['cluster'],data['trains']):
   counts=np.searchsorted(train,times[:,None]+edges[1:])-np.searchsorted(train,times[:,None]+edges[:-1])
   unit_counts.append(counts.mean(0)/.02)
   cc=times[None,:]+LAGS[:,None]
   base=(np.searchsorted(train,cc+.025)-np.searchsorted(train,cc-.025)).mean()/.05
   baseline.append(base)
   for tm,rate in zip(mid,unit_counts[-1]):peth_rows.append(dict(area=data['area'],cluster_id=int(cluster),relative_ms=float(tm*1000),mean_rate_hz=float(rate),local_control_rate_hz=float(base),events=n))
  unit_counts=np.asarray(unit_counts);baseline=np.array(baseline)
  heatmaps.append(unit_counts-baseline[:,None]);summaries.append((unit_counts.mean(0),baseline.mean()))
 vmax=max(np.quantile(np.abs(h),.98) for h in heatmaps)
 for col,(data,heat,summary) in enumerate(zip(all_data,heatmaps,summaries)):
  centers=data['events'];offsets=np.arange(-32,32)
  event_segments=data['raw'][centers[:,None]+offsets]
  control_centers=(data['times'][None,:]+LAGS[:,None])*FS
  control_centers=np.rint(control_centers).astype(int).ravel()
  controls=data['raw'][control_centers[:,None]+offsets]
  f,event_psd=signal.periodogram(event_segments,fs=FS,window='hann',axis=1,detrend='constant',scaling='density')
  _,control_psd=signal.periodogram(controls,fs=FS,window='hann',axis=1,detrend='constant',scaling='density')
  e=event_psd.mean(0);c=control_psd.mean(0)
  axs[0,col].semilogy(f[1:],e[1:],c=COLORS[col],lw=1.1,label='LFP candidates')
  axs[0,col].semilogy(f[1:],c[1:],c='#6f7773',ls='--',lw=.9,label='Nearby controls')
  axs[0,col].axvspan(120,200,color='#00A087',alpha=.10,lw=0)
  axs[0,col].set(xlim=(0,250),xlabel='Frequency (Hz)',ylabel='Raw PSD (µV²/Hz)',
   title=f'{chr(97+col)}  Area {col+1} · {len(centers)} candidates\n{len(data["trains"])} units; {data["passed"].sum()} pass spike gate')
  axs[0,col].set_xticks([0,120,200,250]);axs[0,col].tick_params(axis='x',labelsize=6)
  if col==0:axs[0,col].legend(loc='upper right',fontsize=6)
  image=axs[1,col].imshow(heat,aspect='auto',origin='lower',extent=[-500,500,-.5,len(heat)-.5],
    interpolation='nearest',cmap='RdBu_r',vmin=-vmax,vmax=vmax,rasterized=True)
  axs[1,col].set(xlabel='Time from LFP peak (ms)',ylabel='Unit index (cluster-ID order)')
  axs[1,col].axvline(0,c='black',ls=':',lw=.6)
  rates,base=summary
  axs[2,col].plot(mid*1000,rates,c=COLORS[col],lw=1)
  axs[2,col].axhline(base,c='#6f7773',ls='--',lw=.8)
  axs[2,col].axvspan(-25,25,color=COLORS[2],alpha=.1,lw=0)
  axs[2,col].axvline(0,c='black',ls=':',lw=.6)
  axs[2,col].set(xlabel='Time from LFP peak (ms)',ylabel='Mean unit rate (Hz)',xlim=(-500,500),ylim=(0,None))
  for freq,ev,co in zip(f,e,c):psd_rows.append(dict(area=data['area'],frequency_hz=freq,event_psd_uv2_hz=ev,control_psd_uv2_hz=co,event_windows=len(centers),control_windows=len(control_centers),window_ms=128))
 fig.colorbar(image,ax=axs[1,:],label='Rate − local-control rate (Hz)',shrink=.9,pad=.02)
 write_csv('all_candidate_unit_peth.csv',peth_rows);write_csv('all_candidate_raw_psd.csv',psd_rows)
 save(fig,'all_candidates_frequency_and_unit_responses',
  'All LFP-defined candidates in Mouse 1, including candidates that fail the spike-count gate, so spike recruitment is not forced by the selected event set. Top: mean raw-LFP periodograms in 128 ms Hann windows at candidate peaks and the 32 local controls, frequency spacing 7.8125 Hz; shaded band is 120–200 Hz. Middle: each released unit, ordered by cluster ID, with mean 20 ms-bin rate minus its own control-window mean rate. Shared symmetric color scale uses the largest within-area 98th percentile; extreme colors saturate. Bottom: mean rate across all released local units; dashed line is the control mean. Descriptive within-mouse estimates without inferential confidence intervals; differences do not classify intrinsic cell type or prove phase locking.',
  ['all_candidate_unit_peth.csv','all_candidate_raw_psd.csv','all_mouse01_candidates.csv'])

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 style=cns_rcparams();style.update({'font.sans-serif':['Helvetica Neue','Helvetica','Arial','DejaVu Sans'],
  'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
  'figure.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,
  'axes.titlesize':8,'axes.titleweight':'regular'})
 with plt.rc_context(style):
  data=load();choices=example_figure(data[0]);criterion_figure(data[0],choices);population_figure(data)
 selected=[]
 for j in choices:
  t=data[0]['times'][j]
  byunit=np.array([np.searchsorted(s,t+.025)-np.searchsorted(s,t-.025) for s in data[0]['trains']])
  assert byunit.sum()==data[0]['central'][j]
  selected.append(dict(event_time_s=float(t),central_count=int(data[0]['central'][j]),
   active_units=int((byunit>0).sum()),maximum_spikes_from_one_unit=int(byunit.max()),
   control_mean=float(data[0]['control'][:,j].mean()),control_q90=float(data[0]['threshold'][j]),passes=bool(data[0]['passed'][j])))
 report=dict(mouse=1,selected_examples=selected,selection='Earliest passing and earliest failing candidate in Area 1, no selection by waveform appearance',
  exact_replication='All three area LFP and spike-gated event rates match original results/m01.json',
  sampling_caveat='500 Hz LFP: 2 ms samples; 120–200 Hz gives 4.17–2.5 samples/cycle; Nyquist 250 Hz; fast ripples extending to 600 Hz cannot be assessed',
  status='Figures require final PNG visual inspection; candidate validity is not established by the detector alone')
 (OUT/'inspection_results.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(selected,indent=2),flush=True)
 print(f'Wrote local figures to {OUT}',flush=True)

if __name__=='__main__':main()
