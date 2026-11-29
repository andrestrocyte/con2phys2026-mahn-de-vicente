"""Build the joint answer sheet and execute its fifteen companion notebooks."""
import argparse
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from evidence import ROOT, QUESTIONS, estimates

M, C = nb.v4.new_markdown_cell, nb.v4.new_code_cell
SETUP = """from pathlib import Path
import sys
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/questions.json').exists())
sys.path.insert(0, str(root/'analysis'))
from evidence import QUESTIONS, estimates, cohort_plot
from recording import raw_trial
from publication import use_style
from IPython.display import Image, display
import matplotlib.pyplot as plt
use_style()"""

def notebook(item):
    q = item['q']
    lead = next(m['name'] for m in item['methods'] if m['source']==item['form_source'])
    steps = '\n\n'.join('**'+m['name']+'**  \n'+' → '.join(m['steps']) for m in item['methods'])
    equations = '\n\n'.join('$$'+eq+'$$' for eq in item['equations'])
    links = ' · '.join('['+m['name']+'](../'+m['script']+')' for m in item['methods'])
    cells = [
        M(f"# Q{q} · {item['title']}\n\n{item['question']}\n\n**Our answer · {item['answer']}**\n\n{item['reason']}"),
        M('## From the recording to the measurement\n\n'+steps+'\n\n'+item['detail']+'\n\n'+item['guide']+'\n\n'+equations),
        M('## Inspect one trial\n\nWe show six seconds around stimulus delivery. Vertical lines mark trial events. The bottom panel shows spikes from the units recorded at the same time. Change the mouse (1–18) or excerpt (0–2) to inspect another trial.'),
        C(SETUP+f"\nitem = QUESTIONS[{q-1}]\nraw_trial(mouse=1, window=1)\nplt.show()"),
        M('## Follow the measurement\n\n'+item['caption']),
        C("display(Image(filename=str(root/item['example']), width=800))"),
        M('## Compare the cohort\n\nPoints and whiskers give the reported estimates and 95% intervals. Gray lines connect measurements from the same mouse where mouse estimates are available.' + (' The pooled decoder intervals summarize resampling units and trial folds.' if q in (11,12) else '')),
        C('cohort_plot(item)\nplt.show()\ndisplay(estimates(item).round(4).reset_index(drop=True))'),
        M('## Decide what the difference supports\n\n'+item['check']+'\n\n| Method and interval | Paired difference or resampled contrast | Interval | Units |\n|---|---|---|---|\n'+'\n'.join(item['contrasts'])),
    ]
    movies = {
        1: [('q01-rate','Count spikes over an expanding interval')],
        2: [('q02-power','Sum the included frequency bins')],
        7: [('q07-width','Move the waveform cutoff')],
        12: [('q12-segments','Slide the window through each segment'),
             ('q12-outcome','Move the window across outcome')],
        13: [('q13-dimensions','Add population dimensions in order')],
        15: [('q15-patterns','Follow five voltage samples')],
    }
    for name,title in movies.get(q,[]):
        cells.append(M(f'### {title}\n\n![{title}](../docs/movies/{name}.gif)\n\n'
                       f'[Video](../docs/movies/{name}.mp4) · [Walkthrough guide](../docs/walkthroughs.md)'))
    if q == 5:
        cells += [
            M('### Hold the mice and quality screen fixed\n\n'
              'The table above shows the two original analyses. Below we use the same 16 mice and clean contacts for both frequency ranges and both ways of grouping the contacts. '
              'Read the contrasts to see which leading scores exceed both alternatives. Each interval is paired across mice and uses 98.33% coverage for the three pairwise comparisons within its setting. '
              '[Summary and code](../docs/q05-followup.md)'),
            C("""import pandas as pd
contrasts = pd.read_csv(root / 'data/q05_factorial_contrasts.csv')
display(contrasts.round(4))"""),
        ]
    if q == 10:
        cells += [
            M('### How the first-second pooled fit changes the result\n\n'
              'We averaged the neurons’ correlation curves before fitting one exponential per mouse and area. The table below gives the geometric mean over mice with a fitted curve. '
              'Area 1 had the lowest mean, and the paired interval above shows the uncertainty relative to Area 3. '
              '[Saved fits](../authors/mm/results/q10_murray_per_mouse.csv)'),
            C("""import numpy as np
import pandas as pd
fits = pd.read_csv(root / 'authors/mm/results/q10_murray_per_mouse.csv')
first_second = fits.query('condition == "iti"').dropna(subset=['tau_s'])
first_second = first_second.assign(log_ms=np.log10(1000 * first_second['tau_s']))
summary = first_second.groupby('area')['log_ms'].agg(['mean', 'size'])
display(summary.assign(timescale_ms=10**summary['mean'])
        .drop(columns='mean').rename(columns={'size': 'mice'}).round(1))"""),
        ]
    if q==12:
        cells += [M('### Move the window across the trial\n\nIn the left panel the same 9,840 trials support every position. The 200 ms window starts at the beginning of each segment at 0% and ends at the final event at 100%. On the right we move in 50 ms steps. Later points require longer segments, so progressively fewer trials qualify. Shading shows pointwise 95% mouse intervals.'),
                  C("display(Image(filename=str(root/'docs/figures/questions/q12_rolling.png'), width=830))"),
                  M('Next we align to outcome and move the window in 25 ms steps. Only the endpoints keep the whole window on one side. The highest mean includes spikes from both sides of outcome.'),
                  C("display(Image(filename=str(root/'docs/figures/questions/q12_outcome_rolling.png'), width=750))")]
    cells += [M(f"**Confidence · {item['confidence']}/10.** {item['rating_reason']}\n\nThe questionnaire table uses {lead.lower()}. [Joint answers](../ANSWERS.md) · "+links)]
    return nb.v4.new_notebook(cells=cells)

def sheet():
    lines=['# Con2Phys 2026 · Joint answers','', 'Mathias Mahn and Andrés de Vicente · Working draft for joint review','',
           'We worked through the same recordings using field and spike measurements. Where the initial answers differed, we asked what changed when we held the cells or trials fixed. Each page gives our joint choice and the evidence behind it.', '',
           '[Completed questionnaire](docs/questionnaire.pdf) · [How we ran the analyses](docs/methods.md)','']
    for x in QUESTIONS:
        q=x['q']
        lines.extend([f"## Q{q} · {x['title']}",'',x['question'],'',f"**{x['answer']} · confidence {x['confidence']}/10**",'',x['reason'],'',x['detail'],'',x['check'],'',
                      f"[Recording, equations and estimates](notebooks/q{q:02d}.ipynb)"
                      + (' · [Frequency-by-grouping follow-up](docs/q05-followup.md)' if q == 5 else ''),''])
    lines.extend(['## Questionnaire ratings', '', 'All ratings use the form’s 1–10 scale. Expected consensus is our prediction of how often other teams would choose the same answer.', '',
                  '| Question | Confidence | Prior experience | Expected consensus |','|---|---:|---:|---:|'])
    for x in QUESTIONS:
        lines.append(f"| Q{x['q']} · {x['title']} | {x['confidence']} | {x['experience']} | {x['consensus']} |")
    lines.append('')
    (ROOT/'ANSWERS.md').write_text('\n'.join(lines))

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--question',type=int,choices=range(1,16))
    args=parser.parse_args()
    sheet()
    for item in QUESTIONS:
        q=item['q']
        if args.question and q!=args.question:
            continue
        doc=notebook(item)
        NotebookClient(doc,kernel_name='python3',timeout=120,resources={'metadata':{'path':str(ROOT/'notebooks')}}).execute()
        nb.write(doc,ROOT/f'notebooks/q{q:02d}.ipynb')
        print(f'Q{q} executed',flush=True)
