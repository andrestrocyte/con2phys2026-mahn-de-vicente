"""Build one self-contained article and the official local questionnaire."""
import html,json,math
from pathlib import Path
import numpy as np
from run import ROOT
from content import fmt,assemble
from questionnaire import fill
OUT=ROOT/'output'
ESC=html.escape
def footer(n):
    return f'<footer class="footer"><span>CON²PHYS · private analysis copy</span><span>{n} / 7</span></footer>'
def start(n,label):
    return f'<section class="sheet" id="s{n}"><div class="running"><span class="volume">CON²PHYS</span><span>{label}</span></div>'
def graphics(data):
    xs=[114,360,606];yl=lambda v:210-(v-20)*2.17
    s=['<svg class="chart" role="img" aria-label="Per-mouse held-out balanced decoding accuracy before stimulus, during stimulus to outcome, and after outcome" viewBox="0 0 720 257">']
    for y in [20,40,60,80,100]:
        yy=yl(y);s.append(f'<line x1="47" x2="679" y1="{yy}" y2="{yy}" stroke="#cad9d0"/><text x="38" y="{yy+4}" text-anchor="end" font-size="12">{y}</text>')
    for i,vs in enumerate(data):
        points=' '.join(f'{x},{yl(v):.2f}' for x,v in zip(xs,vs))
        s.append(f'<polyline data-mouse="{i+1}" class="subject" points="{points}"><title>Mouse {i+1} · '+ ' / '.join(f'{v:.1f}%' for v in vs)+'</title></polyline>')
    avg=np.mean(data,axis=0)
    pp=' '.join(f'{x},{yl(v):.2f}' for x,v in zip(xs,avg))
    s.append(f'<polyline class="mean draw" pathLength="1" points="{pp}"/>')
    for j,(x,v,lab) in enumerate(zip(xs,avg,['Before stimulus','Stimulus to outcome','After outcome'])):
        s.append(f'<circle cx="{x}" cy="{yl(v):.2f}" r="4.5" stroke="#fffefa" stroke-width="1.5" fill="#116b65"/><text x="{x}" y="237" text-anchor="middle" font-size="14">{lab}</text>')
    return ''.join(s)+'</svg>'
def spark(data,col,lo,hi,ci,average,label):
    xx=lambda v:3+(v-lo)/(hi-lo or 1)*76
    a=['<svg role="img" aria-label="Mouse estimates, confidence interval and group mean" viewBox="0 0 82 21"><line x1="3" x2="79" y1="11" y2="11" stroke="#d4dcd6"/>']
    for i,r in enumerate(data):
        v=r[col]
        if v is not None:
            y=7+(i*7%9)
            a.append(f'<circle cx="{xx(v):.2f}" cy="{y}" r="1.65" fill="#70928b" opacity=".68"><title>Mouse {i+1} · {label} · {v:.4g}</title></circle>')
    if ci[0] is not None:
        a.append(f'<line x1="{xx(ci[0]):.2f}" x2="{xx(ci[1]):.2f}" y1="11" y2="11" stroke="#122f38" stroke-width="1.8"/>')
    if average is not None:a.append(f'<circle cx="{xx(average):.2f}" cy="11" r="2.5" fill="#9d4628"/>')
    return ''.join(a)+'</svg>'
def card(row,info):
    q=row['q'];c=row['choice'];label=row['labels'][c] if c<3 else 'Insufficient evidence'
    finite=[v for rr in row['values'] for v in rr if v is not None]
    lo,hi=min(finite),max(finite)
    if q==12: names=['Pre-stimulus','Stim. to outcome','Post-outcome']
    else:names=row['labels']
    table=['<table><thead><tr><th>Group</th><th>Mean</th><th>95% CI</th><th>Mice</th><th class="spark">Spread</th></tr></thead><tbody>']
    for i,(name,m,ci,n) in enumerate(zip(names,row['means'],row['ci'],row['n'])):
        spread=spark(row['values'],i,lo,hi,ci,m,name)
        table.append(f'<tr><td>{name}</td><td>{fmt(m,q)}</td><td>{fmt(ci[0],q)}–{fmt(ci[1],q)}</td><td>{n}</td><td class="spark">{spread}</td></tr>')
    table.append('</tbody></table>')
    table.append(f"<div class='units'>{ESC(row['unit'])}</div>")
    if info['gap']:
        table.append('<div class="contrast"><b>Closest paired margin</b><br>'+ESC(info['gap'])+'</div>')
    return f'''<article class="question" id="q{q}"><div class="qhead"><span class="qid">Q{q:02d}</span><h3>{ESC(info['title'])}</h3><span class="choice {'grey' if c==3 else ''}">{label}</span></div><div class="bodygrid"><div><p class="method">{ESC(info['method'])}</p><p class="reading">{ESC(info['reading'])}</p></div><div>{''.join(table)}</div></div></article>'''
def link(url,name):return f'<a href="{url}" rel="noreferrer">{name}</a>'
def main():
    doc=json.loads((ROOT/'results/summary.json').read_text());rows=doc['questions'];meta=doc['meta']
    mice=[json.loads((ROOT/'results'/f'm{i:02d}.json').read_text()) for i in range(1,19)]
    texts=assemble(rows,mice)
    units=sum(sum(m['units']) for m in meta);trials=sum(m['all_trials'] for m in meta);valid=sum(m['complete_trials'] for m in meta)
    q2,q8,q12,q13=rows[1],rows[7],rows[11],rows[12]
    sections=['Overview','Rates, fields and events','Coupling across scales','Cell classes and theta','Time and task information','Population structure','Methods and sources']
    nav=''.join(f'<option value="s{i}">{ESC(name)}</option>' for i,name in enumerate(sections,1))
    body=[f'<nav aria-label="Article navigation"><a href="#s1"><strong>CON²PHYS</strong> / Micropaper</a><div class="navgroup"><label for="jump">Section</label><select id="jump">{nav}</select></div><progress value="0" max="1" aria-label="Reading progress"></progress></nav><main>']
    q12means=q12['means']
    nresolved=sum(r['choice']<3 for r in rows)
    body.extend([start(1,'Systems neuroscience · 5 November 2026'),'<h1>Spikes, fields and task information across three brain areas</h1>',
      '<p class="byline">Private working paper for Andrés de Vicente</p>',
      f'<p class="abstract">Across {units:,} recorded units in 18 mice, Area 3 had {q2["means"][2]/q2["means"][0]:.1f} times the mean broadband field power of Area 1. Its spikes also followed local theta more closely. Area 1, in turn, had the largest estimated effective dimensionality during the stimulus-to-outcome interval. Area 3 carried the most decodable information about A, but adding spikes to an epoch-duration model yielded essentially no extra information.</p>',
      '<figure class="herofig"><div class="fighead"><strong>Decoding variable C through a trial</strong><label class="screenonly small">Highlight <select class="mouse" aria-label="Highlight one mouse"><option value="0">All mice</option>'+''.join(f'<option value="{i}">Mouse {i:02d}</option>' for i in range(1,19))+'</select></label></div>',
      '<span class="small">Held-out balanced accuracy (%)</span>',graphics(q12['values']),
      f'<figcaption><span class="figlabel">Figure 1.</span> Each thin line follows one mouse across the three trial epochs. The heavy line gives the equal-mouse mean ({q12means[0]:.1f}%, {q12means[1]:.1f}%, {q12means[2]:.1f}%). Each epoch uses the same trials and held-out blocks within mouse.</figcaption></figure>',
      f'<div class="callout">Of {trials:,} trials, {valid:,} had a complete, ordered sequence of events inside the recording. The paired comparisons selected a region, pair or epoch in {nresolved} of 15 questions. The other {15-nresolved} use the questionnaire’s fourth option.</div>',footer(1),'</section>'])
    intros=[
    'Firing rate counts events from isolated units. Field power combines currents over a larger volume, while a ripple detector asks whether a particular event recurs.',
    'The same word, connectivity, can describe shared fluctuations, a lagged rhythm or an improvement in a forecast. Here each has its own measurement.',
    'A short extracellular waveform, a consistent spike phase and a synaptic current ratio refer to different properties of a circuit.',
    'A baseline decay is measured in milliseconds. The two task readouts instead ask what can be predicted on a held-out trial.',
    'The number of independent population axes, the strength of a graph partition and the ordering of a voltage trace probe three different kinds of structure.']
    example=mice[0]['diagnostics']['ripple_example'][0]
    def trace(values,y,scale):
        v=np.asarray(values)*1e6
        v-=np.median(v)
        return ' '.join(f'{79+j*3.65:.1f},{y-x*scale:.1f}' for j,x in enumerate(v))
    def event_figure():
        v=np.asarray(example['raw'])*1e6; b=np.asarray(example['band'])*1e6
        scale=16/max(np.max(abs(v-np.median(v))),np.max(abs(b-np.median(b))))
        return f'''<figure class="event"><div class="eventgrid"><div><strong>One detected burst</strong><br>Mouse 01, Area 1<br>{example["time"]:.3f} s</div><svg class="chart" role="img" aria-label="Full-band and ripple-band signals in the same 280 millisecond interval" viewBox="0 0 625 93"><text x="0" y="25" font-size="12">Full band</text><text x="0" y="63" font-size="12">120–200 Hz</text><line x1="334.5" x2="334.5" y1="1" y2="75" stroke="#b2c5bf" stroke-dasharray="2 3"/><polyline class="draw" pathLength="1" points="{trace(example['raw'],22,scale)}" stroke="#183f49" stroke-width="1" fill="none"/><polyline class="draw" pathLength="1" points="{trace(example['band'],59,scale)}" stroke="#a84f30" stroke-width="1.3" fill="none"/><text x="79" y="89" font-size="11">−140 ms</text><text x="335" y="89" font-size="11" text-anchor="middle">peak</text><text x="591" y="89" font-size="11" text-anchor="end">+140 ms</text></svg></div><figcaption><span class="figlabel">Figure 2.</span> First qualifying event on the middle channel of Mouse 01, Area 1. Both traces share a gain. The median-centered full-band range spans {np.ptp(v):.0f} µV.</figcaption></figure>'''
    for b in range(5):
        p=b+2
        body.append(start(p,f'Questions {b*3+1:02d}–{b*3+3:02d}'))
        body.append(f'<h2>{sections[p-1]}</h2><p class="deck">{intros[b]}</p>')
        for row,info in zip(rows[3*b:3*b+3],texts[3*b:3*b+3]):body.append(card(row,info))
        if b==0:body.append(event_figure())
        body.append('<p class="legend">Each dot is one mouse. The bar is the 95% interval for the mean, marked in rust. All three rows share a scale. The paired margin favors the leading mean when positive. Brackets give its 98.33% interval.</p>'+footer(p)+'</section>')
    diag=lambda name:np.array([m['diagnostics'][name] for m in mice],float)
    baseline=sum(m['iti_baselines'] for m in meta)
    durations=[m['T']/60 for m in meta];count_bounds=[m['matched_units'] for m in meta]
    shared=' / '.join(f'{v:.1f}' for v in diag('duration_C').mean(0))
    shifted=' / '.join(f'{v:.1f}' for v in diag('shift_C').mean(0))
    extra=' / '.join(f'{v:.1f}' for v in diag('ripple_with_spike_burst').mean(0))
    body.append(start(7,'Methods, controls and sources')+'<h2>How the calls were made</h2>')
    body.append(f'<div class="methodblock"><h3 class="notehead">Recordings and unit inclusion</h3><p>Dataset v1.1 contains {min(durations):.1f}–{max(durations):.1f} min per mouse. The analysis used the supplied cluster IDs and area assignments, all released units for firing rates, and three fixed depth ranks per area for LFP. The NWB clocks and labels were checked against all 18 native trial CSVs, including the corrected mouse 12 release. The common LFP clock excluded {sum(m["outside_spikes"] for m in meta):,} spikes outside its bounds. Unit curation status and anatomical identity were left unspecified.</p></div>')
    body.append('<div class="methodblock"><h3 class="notehead">Which differences earned a choice?</h3><p>Each area or condition contributed one estimate per mouse. Tables report means and percentile 95% intervals from 20,000 mouse resamples. The leading mean had to beat both alternatives in paired 98.33% intervals, with at least nine paired mice per contrast. This accounts for three pairwise comparisons within each question. The fourth response covers imprecision and an unstable event definition (Q3). Q9 selects Area 1 as an inference from extracellular firing-output and spectral proxies, with uncertainty from cell sampling and waveform-based classification.</p></div>')
    body.append(f'<div class="methodblock"><h3 class="notehead">Controls that change the interpretation</h3><p>For Q3, adding a local population-spike burst criterion gives {extra} events/min in Areas 1–3. For Q10, {baseline:,} trial-free, one-second windows entered the fits. For Q11–12, five contiguous test folds have two-trial guard bands. Training-only z-scores are clipped at ±5. Q11 uses an L2 penalty of 4 and mixes 2% training prior into each prediction. An initial raw-rate decoder produced extreme held-out log losses, which motivated this bounded readout.</p><p>For C, 13 mice had two observed labels and five had a sparse third label. The LDA covariance includes 20% identity shrinkage. Epoch durations alone score {shared}%, while shifted labels score {shifted}%. Yield matching for Q11, Q13 and Q14 samples {min(count_bounds)}–{max(count_bounds)} units per area, matched within mouse.</p></div>')
    body.append('<div class="methodblock"><h3 class="notehead">Analytical lineage</h3><p>The local evil_ephys workflow separates sorting, QC proposals, manual review and atlas alignment. The TENSS late-night ephys notebook supplied the cluster-to-spike counting precedent. The FMI gluthi-Analysis decoder supplied session-wise train/test separation, and eigenDecay supplied the eigenvalue participation ratio. Codex implemented the analysis and drafted this private paper. Participant ratings and authorship decisions belong to their respective reviewers.</p></div>')
    refs=[('https://mchini.github.io/con2phys/how_to_participate.html','CON²PHYS · design and questionnaire'),('https://sandbox.dandiarchive.org/dandiset/218201/draft','DANDI Sandbox 218201 · source recordings'),('https://doi.org/10.1126/science.1589772','Buzsáki et al., 1992 · hippocampal ripples'),('https://doi.org/10.1016/j.clinph.2004.04.029','Nolte et al., 2004 · imaginary coherency'),('https://doi.org/10.1016/j.neuroimage.2010.01.073','Vinck et al., 2010 · phase consistency'),('https://doi.org/10.1016/j.neuroimage.2017.06.078','Gao et al., 2017 · E/I field proxy'),('https://doi.org/10.1038/nn.3862','Murray et al., 2014 · intrinsic timescales'),('https://doi.org/10.1073/pnas.0601602103','Newman, 2006 · modularity'),('https://doi.org/10.1103/PhysRevLett.88.174102','Bandt & Pompe, 2002 · permutation entropy')]
    body.append('<div class="methodblock rule"><h3 class="notehead">Data and methodological references</h3><div class="bibliog">'+''.join(link(url,name) for url,name in refs)+'</div></div>'+footer(7)+'</section></main>')
    script="""const jump=document.querySelector('#jump'), bar=document.querySelector('progress'), sections=[...document.querySelectorAll('.sheet')];jump.addEventListener('change',()=>{location.hash=jump.value});const motion=new IntersectionObserver(entries=>entries.forEach(e=>{if(e.isIntersecting)e.target.classList.add('view')}));document.querySelectorAll('figure').forEach(x=>motion.observe(x));function update(){const room=document.documentElement.scrollHeight-innerHeight;bar.value=room?scrollY/room:1;let active=sections[0];for(const s of sections)if(s.getBoundingClientRect().top<innerHeight*.4)active=s;jump.value=active.id}addEventListener('scroll',update,{passive:true});update();document.querySelector('select.mouse').addEventListener('change',e=>document.querySelectorAll('.subject').forEach(x=>{x.classList.toggle('selected',x.dataset.mouse===e.target.value);x.classList.toggle('dim',e.target.value!=='0'&&x.dataset.mouse!==e.target.value)}));"""
    css=(ROOT/'analysis/paper.css').read_text()
    html_doc='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy" content="default-src &apos;none&apos;; style-src &apos;unsafe-inline&apos;; script-src &apos;unsafe-inline&apos;; base-uri &apos;none&apos;; form-action &apos;none&apos;"><title>Spikes, fields and task information · CON²PHYS</title><style>'+css+'</style></head><body>'+''.join(body)+'<script>'+script+'</script></body></html>'
    (OUT/'con2phys-micropaper.html').write_text(html_doc)
    fill(rows,texts,fmt)
if __name__=='__main__':main()
