"""Build and execute the private notebook suite from cohort outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat as nb
from nbclient import NotebookClient

from notebook_text import NOTEBOOKS, QUESTIONS, READOUT
from cohort import OUT, ROOT

DEST = ROOT / 'output/jupyter-notebook/rigorous'
SCAFFOLD = Path.home() / '.codex/skills/jupyter-notebook/scripts/new_notebook.py'
SETUP = """from pathlib import Path
import sys
import json
import pandas as pd
from IPython.display import display, Image
from matplotlib import pyplot as plt

%matplotlib inline

here = Path.cwd().resolve()
ROOT = next(p for p in (here, *here.parents) if (p / 'source' / 'assets.json').is_file())
sys.path.insert(0, str(ROOT / 'analysis' / 'rigorous'))
from notebook_figures import (
    evidence, example, inference, publish_figure, raw_excerpt, ripple_depth_example, variant_table, workflow,
)
OUT = ROOT / 'results' / 'rigorous'
EXAMPLE_MOUSE = 1  # Change to any of the 18 mice, then rerun the example cells.
"""
M = nb.v4.new_markdown_cell
C = nb.v4.new_code_cell


def format_numbers(xs):
    return ', '.join(f'{x:.3g}' if x is not None else 'unavailable' for x in xs)


def interpretation(row):
    q=row['q']
    v=row['variants'][row['primary']]
    lead=row['labels'][v['lead']]
    values=[a[0] for a in v['estimates']]
    sentences = [f"**Revised choice · {row['choice']}**",
                 f"The primary cohort estimates in the order shown below are **{format_numbers(values)} {row['units']}**."]
    if q==3:
        sentences.append(f"{lead} leads by the candidate-rate screen. Its biological classification is unvalidated.")
    elif q==9:
        sentences.append(f"{lead} leads on the broad:narrow output proxy. The prior form marked Area 1 under that interpretation. The revised choice applies to the synaptic ratio in the prompt.")
    elif row['choice']=='Not enough data / no differences':
        sentences.append(f"{lead} has the nominal lead. The paired evidence does not establish a unique winner.")
    else:
        sentences.append(f"The two paired comparisons involving {lead} both support the lead under this definition.")
    return '\n\n'.join(sentences)


def appendix(q):
    if q==3:
        return [M("The left-to-right examples show why filtering alone is insufficient. The second figure reports matched spikes independently of the LFP decision. The full detector, threshold grid and injection diagnostics are retained in the earlier [ripple analysis](../../q3-reanalysis/README.md)."),
                C("""for file in ['accepted_and_rejected_raw_examples.png', 'independent_spike_recruitment.png',
             'injected_signal_benchmark.png']:
    display(Image(filename=str(ROOT / 'output/q3-reanalysis' / file), width=850))"""),
                M("The spatial check runs the same detector on seven fixed channel ranks per area. Peaks grouped within 16 ms count as one candidate. The table below compares candidates with at least two detecting sites to coincidence after small site-specific shifts. The map shows raw voltage at every released channel around the event with most sites in agreement for the example mouse. Both estimates describe candidate agreement in data with a shared external reference."),
                C("publish_figure(ripple_depth_example(EXAMPLE_MOUSE), f'q03_mouse{EXAMPLE_MOUSE:02}_spatial')")]
    if q==7:
        return [M("The earlier [waveform gallery](../../q07-waveforms/index.html) provides a cell-by-cell trace and spike-train diagnostics. Its integer-sample widths are a separate implementation of the same proxy.")]
    if q==10:
        return [M("Solid example curves pass the fit criteria. Dashed curves failed at least one criterion. The table shows how often fits were retained across 60 block resamples of the example recording. The main confidence intervals resample mice."),
                C("""doc = json.loads((OUT / 'spike_metrics' / f'm{EXAMPLE_MOUSE:02}.json').read_text())
current = doc['timescale']['iti']
pd.DataFrame([
    {'Area': j, 'Trial-free windows': current['windows'], 'Raw fit (ms)': a['fit'][1],
     'Included fit (ms)': a['fit'][0], 'R²': a['fit'][2],
     'Accepted resamples': sum(v is not None for v in a['bootstrap'])}
    for j, a in enumerate(current['areas'], 1)
]).round(2)""")]
    if q==12:
        return [M("Five mice have a third C code, often with very few trials. The earlier [decoding gallery](../../q12-decoding/index.html) lists support in each fold. Here, exact example counts and class chance are reconstructed from the saved out-of-fold data."),
                C("""dec = json.loads((OUT / 'decode' / f'm{EXAMPLE_MOUSE:02}.json').read_text())
support = pd.crosstab(dec['folds'], [dec['C_codes'][i] for i in dec['C']],
                      rownames=['Held-out fold'], colnames=['Released C code'])
display(support)
print(f"Fixed 200 ms prefixes use {dec['fixed_exposure_trials']} of {dec['n_trials']} trials.")""")]
    return []


def links():
    return '\n'.join(f"- [{title}]({name}.ipynb) · " + ', '.join(f'Q{q}' for q in qq)
                     for name,title,qq in NOTEBOOKS)


def create(name,title,cells,execute=True):
    path=DEST/(name+'.ipynb')
    if not path.exists() and SCAFFOLD.exists():
        subprocess.run([sys.executable,str(SCAFFOLD),'--kind','experiment','--title',title,'--out',str(path)],check=True)
    notebook=nb.read(path,as_version=4) if path.exists() else nb.v4.new_notebook()
    notebook.cells=cells
    notebook.metadata.kernelspec={'name':'con2phys-local','display_name':'CON²PHYS local','language':'python'}
    nb.validate(notebook)
    if execute:
        client=NotebookClient(notebook,timeout=300,kernel_name='con2phys-local')
        notebook=client.execute(cwd=str(DEST))
    nb.write(notebook,path)
    print('executed' if execute else 'built',path.name,flush=True)


def overview(rows):
    coverage=json.loads((OUT/'provenance.json').read_text())['coverage']
    return [
        M(f"""# CON²PHYS · revised answer book

Private analysis of **18 mice**, **{coverage['units']:,} released units**, **{coverage['lfp_sites']:,} LFP channels** and **{coverage['eligible_trials']:,} complete trials**. Use the answer table to find a question, then open its notebook for the reasoning, source traces and paired evidence.

{links()}

The challenge uses shared recordings to see how different scientific definitions affect answers. Area identities and the meanings of A, B and C are anonymized. The notebooks state the quantity they estimate and test what happens under other reasonable definitions. [Organizer documentation](https://mchini.github.io/con2phys/)

### How to read a choice

An animal is the replicate. The 95% intervals describe the cohort mean for each entry. To choose between three entries, compare within the same mice and require that both contrasts against the nominal leader exclude zero with 98.33% intervals. At least nine paired mice are needed for a ranking. These are percentile bootstrap intervals from 30,000 seeded resamples, with Bonferroni adjustment for the three contrasts per question and definition. Sensitivity analyses are descriptive across definitions. “Not enough data / no differences” is the questionnaire's fourth option. Here it means the data and analysis cannot support a unique choice or identify the requested physiological quantity."""),
        C(SETUP),
        C("""answers = json.loads((OUT / 'summary.json').read_text())
table = []
for row in answers:
    q = row['q']
    current, estimates, _, previous = evidence(q)
    summary = ', '.join(f'{x:.3g}' for x in estimates['Mean'])
    table.append([q, previous, current['choice'], current['primary'], summary, current['units']])
pd.DataFrame(table, columns=['Question', 'Earlier choice', 'Revised choice', 'Primary analysis',
                             'Means in questionnaire order', 'Units']).set_index('Question')"""),
        M("""### From timestamps and voltages to trial features

A released spike time is a point on the recording clock in seconds and belongs to one cluster. The continuous low-frequency field signal is sampled at 500 Hz. The separate unit-average action-potential waveforms lie on a 30 kHz template clock. Depth columns run from deepest to most superficial in each anonymous region, with 20 µm between released sites. A trial has ordered times for trial start, stimulus start, outcome and trial end. A and B are binary codes, while C has two or three observed codes depending on the mouse. Use the four-event sequence and its exact timestamps to assign each spike to an epoch. Intervals include the left boundary and exclude the right.

The upper trace panel shows all released spike trains, color-coded by area. The second shows one raw LFP channel per area, centered on the same clock and using a separate display scale for each trace. Dashed lines mark the four trial events. The accompanying table counts missing event times and disordered rows based on the original timestamps. The retained NWB metadata were compared with 18 separately supplied trial CSVs."""),
        C("""publish_figure(raw_excerpt(EXAMPLE_MOUSE), 'raw_trial')
audit = pd.read_csv(OUT / 'recording_audit.csv')
display(audit.round({'minutes': 1}))"""),
        M("""### Reproduce and verify

- The [workspace README](../../../README.md) explains the full workflow and records the earlier question-specific work.
- Caches contain exact per-mouse measurements, decoder predictions, channel spectra and paired comparisons. The [provenance file](../../../results/rigorous/provenance.json) fingerprints source data, code and results.
- The 162 earlier channel spectra are independently recomputed from the retained LFP and matched to integrated full-channel estimates. Synthetic inputs check entropy, phase lag, spike–field phase consistency and directional prediction.
- Each notebook can run offline from the compact output tables and retained source arrays. Change the mouse in the setup cell to inspect another recording. The heavy whole-channel calculations use the pinned NWB inputs on FMI SLURM. The locally executed analyses start from the retained spikes and native trial clocks."""),
    ]


def sections(rows,title,questions):
    cells=[M(f"""# {title}

[All answers and recording audit](00_start_here.ipynb) · [Reproduction instructions](../../../README.md)

Each question has an analysis map, a recording-level example, mouse-level paired uncertainty, and a sensitivity table. Units in each sensitivity row follow the metric named on that row. For model-dependent questions, the target, exposure, model and scoring rule are part of the answer."""),
           C(SETUP)]
    code={1:'spike_metrics.py',2:'lfp.py',3:'ripple_spatial.py',4:'spike_metrics.py',5:'lfp.py',6:'directed.py',
          7:'spike_metrics.py',8:'lfp.py',9:'spike_metrics.py',10:'spike_metrics.py',11:'decode.py',12:'decode.py',
          13:'spike_metrics.py',14:'spike_metrics.py',15:'lfp.py'}
    for q in questions:
        question,steps,method=QUESTIONS[q]
        method += f"\n\n[Estimator source](../../../analysis/rigorous/{code[q]})." 
        cells.extend([M(f"## Q{q:02} · {question}\n\n"+interpretation(rows[q-1])),
                      C(f"fig = workflow({steps!r})\ndisplay(fig)\nplt.close(fig)"),
                      M(method)])
        if q==3:
            cells.extend(appendix(q))
        else:
            cells.append(C(f"publish_figure(example({q}, EXAMPLE_MOUSE), f'q{q:02}_mouse{{EXAMPLE_MOUSE:02}}_intermediate')"))
            cells.extend(appendix(q))
        cells.extend([
            M("### Cohort evidence\n\nEach thin line links entries from the same mouse. Diamonds with intervals show cohort means. The paired comparisons use matched animals and the order “first minus second” shown in the table."),
            C(f"""result, means, paired, previous = evidence({q})
display(means.round(5), paired.round(5))
publish_figure(inference({q}), 'q{q:02}_paired_evidence')"""),
            M("### Sensitivity to the definition\n\nA nominal lead is the highest or lowest mean, according to the question. The final column indicates whether the comparison against both alternatives passes the paired interval rule for that row."),
            C(f"variant_table({q}).round(5)"),
            M(READOUT[q]),
        ])
    return cells


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='*')
    p.add_argument('--no-execute',action='store_true')
    args=p.parse_args()
    names=set(args.names)
    os.environ['JUPYTER_PATH']=str(ROOT/'.jupyter/share/jupyter')+(
        ':'+os.environ['JUPYTER_PATH'] if os.environ.get('JUPYTER_PATH') else '')
    DEST.mkdir(exist_ok=True,parents=True)
    rows=json.loads((OUT/'summary.json').read_text())
    if not names or '00_start_here' in names:
        create('00_start_here','CON²PHYS · revised answer book',overview(rows),not args.no_execute)
    for name,title,questions in NOTEBOOKS:
        if not names or name in names:
            create(name,title,sections(rows,title,questions),not args.no_execute)

if __name__=='__main__':
    main()
