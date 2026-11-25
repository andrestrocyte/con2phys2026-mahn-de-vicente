"""Labeled injections into real postprocessed LFP; never treated as observed events."""
import json
import numpy as np
from scipy import signal
from q3_reanalysis import ROOT, OUT, CONFIG, FS, bandpass, detect, write_rows


def main():
    rng=np.random.default_rng(CONFIG['seed'])
    rows=[];examples={}
    seconds=5;length=seconds*FS;target=2.5
    relative=np.arange(length)/FS-target
    with np.load(ROOT/'source/derived_inputs/m01_lfp.npz') as source:
        for area in [1,2,3]:
            full=source[f'a{area}c1'].astype(float)*1e6
            backgrounds=[]
            for attempt in range(200):
                first=int(rng.integers(2*FS,len(full)-length-2*FS))
                x=full[first:first+length]
                baseline,_=detect(x,CONFIG['primary_band_hz'])
                if not any(r['accepted'] and abs(r['time_s']-target)<.15 for r in baseline):
                    backgrounds.append((first/FS,x))
                if len(backgrounds)==8:break
            assert len(backgrounds)==8
            for bg,(recording_start,x) in enumerate(backgrounds):
                noise=bandpass(x,CONFIG['primary_band_hz'])
                sigma=1.4826*np.median(np.abs(noise-np.median(noise)))
                signals=[('sham',0.,0.,0.,np.zeros(length))]
                for frequency in [100,140,180]:
                    for cycles in [4,6,8]:
                        duration=cycles/frequency
                        envelope=np.where(abs(relative)<=duration/2,.5*(1+np.cos(2*np.pi*relative/duration)),0)
                        for snr in [4,8,12]:
                            wave=snr*sigma*envelope*np.cos(2*np.pi*frequency*relative+rng.uniform(-np.pi,np.pi))
                            signals.append(('oscillation',frequency,cycles,snr,wave))
                for snr in [4,8,12]:
                    gaussian=np.exp(-.5*(relative/.002)**2)
                    biphasic=relative/.002*gaussian
                    step=(abs(relative)<.005).astype(float)
                    burst=rng.standard_normal(length)*np.exp(-.5*(relative/.02)**2)
                    burst/=max(abs(burst).max(),1e-12)
                    for name,wave in [('sharp_gaussian',gaussian),('sharp_biphasic',biphasic),('brief_step',step),('broadband_noise_burst',burst)]:
                        wave=wave/max(abs(wave).max(),1e-12)*snr*sigma
                        signals.append((name,0.,0.,snr,wave))
                for name,frequency,cycles,snr,wave in signals:
                    events,detail=detect(x+wave,CONFIG['primary_band_hz'])
                    amplitude=any(abs(r['time_s']-target)<.15 for r in events)
                    accepted=any(r['accepted'] and abs(r['time_s']-target)<.15 for r in events)
                    rows.append(dict(area=area,background=bg,background_recording_start_s=recording_start,
                      signal=name,frequency_hz=frequency,nominal_cycles=cycles,amplitude_over_band_MAD_sigma=snr,
                      amplitude_candidate_at_target=amplitude,accepted_at_target=accepted))
                    if area==1 and bg==0 and ((name=='oscillation' and frequency==140 and cycles==8 and snr==12) or
                                             (name=='sharp_biphasic' and snr==12)):
                        examples[name+'_raw']=x+wave
                        examples[name+'_injection']=wave
                        examples[name+'_band']=detail['bp']
                        examples[name+'_accepted']=np.array([r['time_s'] for r in events if r['accepted']])
            print(f'Injection benchmark area {area}: {len(rows)} cases so far',flush=True)
    write_rows(OUT/'injection_cases.csv',rows)
    np.savez_compressed(OUT/'injection_examples.npz',time_ms=relative*1000,**examples)
    (OUT/'injection_scope.json').write_text(json.dumps(dict(
      description='Synthetic waveforms added to eight real 5-second backgrounds per area in Mouse 1. Detection within ±150 ms of the injection center.',
      positive='Hann-tapered 100/140/180 Hz sinusoids, 4/6/8 nominal cycles, peak amplitudes 4/8/12 times robust bandpass noise SD.',
      negative='Sham, 2 ms Gaussian, derivative Gaussian, 10 ms step, and broadband noise burst; peak voltage amplitudes matched to sinusoid grid.',
      background_selection='Eight random backgrounds per area with no pre-existing accepted event within ±150 ms of the target. Sham acceptance is therefore zero by construction, not an estimate of background false-positive rate.',
      sampling='Injected after the unknown acquisition/preprocessing chain. This tests the released-signal algorithm, not sensitivity to neural sources before acquisition filtering.',
      generalization='Benchmarks on selected Mouse 1 backgrounds; not ground-truth precision or false-positive rates for the cohort.',
      configuration=CONFIG['version'],cases=len(rows)),indent=2)+'\n')


if __name__=='__main__':main()
