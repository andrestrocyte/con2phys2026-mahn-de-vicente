"""Render and execute three private evidence-review notebooks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat as nb
from nbclient import NotebookClient

from figures import ROOT,DEST
from notes import BOOKS,NOTES

SETUP="""from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np
from IPython.display import Image, display
import matplotlib.pyplot as plt
%matplotlib inline

cwd = Path.cwd()
ROOT = next(p for p in (cwd, *cwd.parents) if (p/'source/assets.json').exists())
sys.path.insert(0, str(ROOT/'analysis/evidence_review'))
from figures import compare, followup, ccg
sys.path.insert(0, str(ROOT/'analysis/rigorous'))
from notebook_figures import workflow
OUT = ROOT/'results/evidence_review'
FIGURES = ROOT/'output/jupyter-notebook/rigorous/figures'
estimates = pd.read_csv(OUT/'estimates.csv')
contrasts = pd.read_csv(OUT/'contrasts.csv')
revised = json.loads((ROOT/'results/rigorous/summary.json').read_text())
"""
C=nb.v4.new_code_cell
M=nb.v4.new_markdown_cell

RAW={
3:'q03_mouse01_spatial.png',4:'q04_mouse01_intermediate.png',5:'q05_mouse01_intermediate.png',
6:'q06_mouse01_intermediate.png',7:'q07_mouse01_intermediate.png',9:'q09_mouse01_intermediate.png',
10:'q10_mouse01_intermediate.png',11:'q11_mouse01_intermediate.png',14:'q14_mouse01_intermediate.png'
}


def section(q):
    doc=NOTES[q]
    cells=[M(f"## Q{q} · {doc['title']}\n\n{doc['answer']}"),
           C(f"fig = workflow({doc['steps']!r})\ndisplay(fig)\nplt.close(fig)"),
           M("### Starting evidence\n\nThis figure is from the revised analysis. It shows a recording-level example or an earlier analysis used as the starting point."),
           C(f"display(Image(filename=str(FIGURES/{RAW[q]!r}), width=800))")]
    if q in (9,11):
        cells.extend([M("### Original and revised report"),
                      C(f"display(Image(filename=str(compare({q})), width=800))")])
    cells.extend([M("### Additional analysis\n\n"+doc['method']),
                  C(f"display(Image(filename=str(followup({q}, {doc['plots']!r}, {doc['units']!r})), width=800))")])
    if q==9:
        cells.extend([M("Shading marks 1–4 ms after the source spike. The example uses the largest standardized absolute short-lag deviation within each area. This is an illustration independent of the screen verdict."),
                      C("display(Image(filename=str(ccg()), width=800))")])
    if q==10:
        cells.extend([M("Within a single recording, compare the full autocorrelation to alternate-ITI splits. Blue and orange spans show the two prespecified averaging bands."),
                      C("""d = json.loads((OUT/'m01.json').read_text())['q10']
fig, axes = plt.subplots(1, 3, figsize=(8, 2.4), sharey=True, layout='constrained')
for i, (ax, row) in enumerate(zip(axes,d), 1):
    lag = 50*np.arange(1, len(row['acf'])+1)
    ax.axvspan(100,250,color='#DEEBF5')
    ax.axvspan(300,450,color='#F9E9E4')
    ax.plot(lag,row['split_a'],':',color='.55')
    ax.plot(lag,row['split_b'],'--',color='.55')
    ax.plot(lag,row['acf'],color='#3C5488')
    ax.set(title=f'Area {i}', xlabel='Lag (ms)')
axes[0].set_ylabel('Spike-count correlation')
plt.show()""")])
    cells.extend([M("### Cohort estimates and paired comparisons\n\nThe colored diamonds and bars on the follow-up plot are mean and 95% mouse-bootstrap intervals. Thin lines join the same mouse across groups. The paired table shows first minus second with 98.33% intervals. Leave-one-mouse-out minima and maxima are influence checks. Exploratory variants share the same recordings and their intervals adjust for three paired contrasts within each definition."),
                  C(f"display(estimates.query('question == {q}').round(4))\ndisplay(contrasts.query('question == {q}').round(4))")])
    cells.extend([M("### Previous sensitivity analyses\n\nMeans below retain the units of each previous definition. ‘Paired leader’ reports agreement against both alternatives within that definition."),
                  C(f'''prior = revised[{q-1}]
pd.DataFrame([
    [name, *[x[0] for x in detail['estimates']],
     prior['labels'][detail['lead']] if detail['supported'] else 'Unresolved']
    for name, detail in prior['variants'].items()
], columns=['Previous definition', *prior['labels'], 'Paired leader']).round(4)''')])
    return cells


def create():
    os.environ['JUPYTER_PATH']=str(ROOT/'.jupyter/share/jupyter')+(
        ':'+os.environ['JUPYTER_PATH'] if os.environ.get('JUPYTER_PATH') else '')
    scaffold=Path.home()/'.codex/skills/jupyter-notebook/scripts/new_notebook.py'
    for stem,title,qs in BOOKS:
        dest=DEST/(stem+'.ipynb')
        if not dest.exists():
            subprocess.run([sys.executable,str(scaffold),'--kind','experiment','--title',title,'--out',str(dest)],check=True)
        links='\n'.join(f'- [{name}]({id_}.ipynb)' for id_,name,_ in BOOKS if id_!=stem)
        cells=[M(f"""# {title}

Follow-up to the [revised CON²PHYS answer book](../rigorous/00_start_here.ipynb). All analyses are private. The additional methods are exploratory and use the same 18 recordings. Each section identifies what the release can measure and where an interpretation requires missing ground truth.

{links}
"""),C(SETUP)]
        for q in qs:
            cells+=section(q)
        cells.append(M("""### Reproduction

The follow-up estimators are in [measure.py](../../../analysis/evidence_review/measure.py), mouse-level bootstrap aggregation in [aggregate.py](../../../analysis/evidence_review/aggregate.py), and chart code in [figures.py](../../../analysis/evidence_review/figures.py). Run these through the existing local CON²PHYS Python environment. Saved mouse outputs are in [results/evidence_review](../../../results/evidence_review)."""))
        doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(name='con2phys-local',language='python',display_name='CON²PHYS local')})
        nb.validate(doc)
        nb.write(NotebookClient(doc,timeout=300,kernel_name='con2phys-local').execute(cwd=str(DEST)),dest)
        print(f'executed {dest.name}',flush=True)


if __name__=='__main__':
    create()
