"""Combine cohort stages at the mouse level and export paired evidence."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/rigorous'
QUESTION = {
    1: ('Hz','mean'), 2: ('µV²','all-channel mean'), 3: ('candidates/min','80–200 Hz screen'),
    4: ('absolute r above null','shift-corrected'), 5: ('debiased squared wPLI','debiased squared wPLI'),
    6: ('bits/1,000 bins','matched Poisson gain'), 7: ('% of classifiable units','≤0.35 ms'),
    8: ('PPC','between 2 s blocks'), 9: ('log₂ output proxy','1 Hz pseudocount'),
    10: ('ms','1 s ITI'), 11: ('bits/trial','matched neural features'),
    12: ('balanced recall (%)','full epochs'), 13: ('dimensions','matched participation ratio'),
    14: ('modularity Q','resolution 1'), 15: ('normalized entropy','4 ms spacing')
}
MINIMIZE = {1,10,14}
AREA = ['Area 1','Area 2','Area 3']
GROUPS = {5:['1 ↔ 2','1 ↔ 3','2 ↔ 3'],6:['1 → 2','3 → 2','3 → 1'],
          12:['Trial start → stimulus','Stimulus → outcome','Outcome → trial end']}
UNIDENTIFIED = {3,9}


def read_stage(stage):
    paths = [OUT/stage/f'm{m:02d}.json' for m in range(1,19)]
    docs = [json.loads(p.read_text()) for p in paths]
    if stage == 'lfp_full':
        assert all(d['all_channels'] for d in docs)
    assert [d['mouse'] for d in docs] == list(range(1,19))
    return docs


def vectors():
    spikes, decode, directed, lfp = [read_stage(s) for s in ('spike_metrics','decode','directed','lfp_full')]
    with (ROOT/'output/q3-reanalysis/per_mouse_summary.csv').open() as f:
        ripple = list(csv.DictReader(f))
    ripple_depth = read_stage('ripple_depth')
    ripple_spatial = read_stage('ripple_spatial')
    data = {q:{} for q in QUESTION}

    def put(q,key,mouse,triplet):
        data[q].setdefault(key,[]).append((mouse,np.asarray(triplet,float)))

    for m,(s,d,g,f) in enumerate(zip(spikes,decode,directed,lfp),1):
        area = s['areas']
        for j,name in enumerate(['mean','median unit','median 60 s population']):
            put(1,name,m,[a['rate'][j] for a in area])
        p = [np.asarray(a)*1e12 for a in f['power']]
        put(2,'all-channel mean',m,[a[:,0].mean() for a in p])
        put(2,'median channel',m,[np.median(a[:,0]) for a in p])
        put(2,'exclude 50/60 Hz',m,[a[:,1].mean() for a in p])
        put(2,'middle channel',m,[a[len(a)//2,0] for a in p])
        for j,name in enumerate(['shift-corrected','detrended |r|','signed r','raw |r|','within-block shift null']):
            put(4,name,m,[a['interactions'][j] for a in area])
        put(4,'after held-out trial-event mean subtraction',m,[a['task_conditioned_interaction'] for a in area])
        for j,name in enumerate(['debiased squared wPLI','imaginary coherence','magnitude-squared coherence']):
            put(5,name,m,[np.mean(np.asarray(a['depth_pairs'])[3,:,j]) for a in f['connectivity']])
        for j,name in enumerate(['4–8 Hz wPLI²','8–15 Hz wPLI²','15–30 Hz wPLI²']):
            put(5,name,m,[np.mean(np.asarray(a['depth_pairs'])[j,:,0]) for a in f['connectivity']])
        put(6,'matched Poisson gain',m,np.mean(g['matched'],axis=0)[:3,0])
        put(6,'matched gain per spike',m,np.mean(g['matched'],axis=0)[:3,1])
        for key,title in [('all_units','all units'),('reversed','time-reversed all-unit data'),('without_task','all units without task regressors')]:
            put(6,title,m,np.asarray(g[key])[:3,0])
        for j,c in enumerate([.25,.30,.35,.40,.45,.50]):
            put(7,f'≤{c:.2f} ms',m,[100*a['narrow'][j] for a in area])
        for j,name in enumerate(['all spikes','between 2 s blocks']):
            put(8,name,m,[np.nanmean(np.array(a,float)[:,j]) for a in f['phase']])
        for j,pc in enumerate(['0.1','1','5']):
            put(9,f'{pc} Hz pseudocount',m,[a['firing_proxy'][j] for a in area])
        put(9,'30–70 Hz PSD slope',m,[np.mean(x) for x in f['slope']])
        for key,title in [('iti','1 s ITI'),('iti40','ITI, 40 ms bins'),('foreperiod','pre-stimulus foreperiod')]:
            x = s['timescale'].get(key)
            v = x['areas'] if x else [{'fit':[None], 'no_offset':[None], 'fit_from_first':[None]}]*3
            put(10,title,m,[a['fit'][0] for a in v])
            if key=='iti':
                put(10,'ITI, no pedestal',m,[a['no_offset'][0] for a in v])
                put(10,'ITI, including the first lag',m,[a['fit_from_first'][0] for a in v])
        for k,title in [('area_score','matched neural features'),('added_over_duration','neural gain over durations'),
                        ('equal_exposure','equal within-trial exposure'),('all_units','all recorded units'),('shifted','shifted labels')]:
            put(11,title,m,[np.mean(a[k]) for a in d['a']])
        for k,title in [('full','full epochs'),('logistic','nested logistic regression'),('equal','matched within trial'),
                        ('fixed_200ms','first 200 ms, matched trials'),('full_on_fixed_trials','full epochs, same 200 ms eligible trials'),('common','common C codes 0 and 2'),
                        ('duration','duration only'),('shifted','shifted labels')]:
            put(12,title,m,[100*np.mean(a[k]) for a in d['c']])
        for j,title in enumerate(['matched participation ratio','cross-split second moment','after peri-event mean subtraction']):
            put(13,title,m,[np.mean(np.asarray(a['draws'])[:,j]) for a in s['dimension']])
        put(13,'full sample, unmatched',m,[a['full'] for a in s['dimension']])
        for j,title in enumerate(['resolution 0.75','resolution 1','resolution 1.25','detrended at resolution 1']):
            put(14,title,m,[np.mean(np.asarray(a['draws'])[:,j]) for a in s['modularity']])
        put(14,'full sample, unmatched',m,[a['full'] for a in s['modularity']])
        for j,delay in enumerate([2,4,8,16]):
            put(15,f'{delay} ms spacing',m,[np.mean(np.asarray(a)[:,j,0]) for a in f['entropy']])
            if delay==4:
                put(15,'fraction of untied patterns',m,[np.mean(np.asarray(a)[:,j,1]) for a in f['entropy']])
                put(15,'midpoint minus spectrum-matched surrogate',m,np.asarray(f['entropy_minus_surrogate'])[:,j])
    for label in ['80–200','80–150','100–180','120–200']:
        src = label.replace('–','-')
        for m in range(1,19):
            rr = sorted([r for r in ripple if int(r['mouse'])==m and r['band']==src],key=lambda r:int(r['area']))
            assert len(rr)==3
            put(3,label+' Hz screen',m,[float(r['rate_per_min']) for r in rr])
    for m,result in enumerate(ripple_depth,1):
        depth = np.asarray(result['candidate_rate_by_depth'])
        middle = np.asarray(data[3]['80–200 Hz screen'][m-1][1])
        assert np.allclose(depth[:,1],middle,atol=1e-10)
        put(3,'80–200 Hz three-depth mean',m,depth.mean(1))
        put(3,'80–200 Hz lower retained channel rank',m,depth[:,0])
        put(3,'80–200 Hz upper retained channel rank',m,depth[:,2])
    for m,result in enumerate(ripple_spatial,1):
        rows = result['areas']
        middle = [r['individual_candidates'][3]/r['exposure'] for r in rows]
        assert np.allclose(middle,data[3]['80–200 Hz screen'][m-1][1],atol=1e-10)
        put(3,'80–200 Hz seven-depth mean',m,[np.mean(r['individual_candidates'])/r['exposure'] for r in rows])
        put(3,'80–200 Hz unique events, at least two depths',m,[r['support_two']/r['exposure'] for r in rows])
        put(3,'80–200 Hz depth-shift coincidence control',m,[np.mean(r['support_null'])/r['exposure'] for r in rows])
    return data


def bootstrap(x,rng,level):
    if not len(x):
        return [None,None,None,0]
    bs = x[rng.integers(len(x),size=(30000,len(x)))].mean(1)
    alpha = (1-level)/2
    return [float(x.mean()),*np.quantile(bs,[alpha,1-alpha]).tolist(),len(x)]


def summarize():
    data = vectors()
    rng = np.random.default_rng(20261124)
    outputs = []
    long = []
    for q,variants in data.items():
        units,primary = QUESTION[q]
        labels = GROUPS.get(q,AREA)
        analyses = {}
        for key,rows in variants.items():
            assert [m for m,_ in rows]==list(range(1,19))
            x = np.stack([v for _,v in rows])
            long.extend((q,key,m,label,float(z)) for m,values in rows
                        for label,z in zip(labels,values) if np.isfinite(z))
            estimates = [bootstrap(a[np.isfinite(a)],rng,.95) for a in x.T]
            diffs = {}
            for a,b in itertools.combinations(range(3),2):
                delta = x[:,a]-x[:,b]
                diffs[f'{a}-{b}'] = bootstrap(delta[np.isfinite(delta)],rng,1-.05/3)
            means = np.array([a[0] for a in estimates],float)
            direction = -1 if q in MINIMIZE else 1
            lead = int(np.nanargmax(direction*means)) if np.isfinite(means).any() else None
            clear = []
            for (a,b),(_,lo,hi,n) in zip(itertools.combinations(range(3),2),diffs.values()):
                if lead is None or lead not in (a,b):
                    continue
                orientation = 1 if a==lead else -1
                supporting = lo if direction*orientation>0 else -hi
                clear.append(n>=9 and supporting>0)
            analyses[key] = dict(estimates=estimates,contrasts=diffs,lead=lead,
                                 supported=bool(len(clear)==2 and all(clear)))
        primary_result = analyses[primary]
        choice = labels[primary_result['lead']] if q not in UNIDENTIFIED and primary_result['supported'] else 'Not enough data / no differences'
        outputs.append(dict(q=q,units=units,primary=primary,labels=labels,choice=choice,
                            variants=analyses))
    (OUT/'summary.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2,allow_nan=False))
    with (OUT/'per_mouse.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['question','analysis','mouse','group','estimate'])
        w.writerows(long)
    with (OUT/'paired_contrasts.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['question','analysis','first_group','second_group','difference','lo98.33','hi98.33','paired_mice'])
        for d in outputs:
            for name,result in d['variants'].items():
                for pair,v in result['contrasts'].items():
                    i,j = map(int,pair.split('-'))
                    w.writerow([d['q'],name,d['labels'][i],d['labels'][j],*v])
    return outputs


if __name__=='__main__':
    for d in summarize():
        r = d['variants'][d['primary']]
        print(f"Q{d['q']:02} {d['choice']}: {r['estimates']}")
