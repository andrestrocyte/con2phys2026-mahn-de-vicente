"""Local data access and small display utilities shared by the four tutorials."""
import json
from pathlib import Path
from html import escape
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import HTML,display
from matplotlib_inline.backend_inline import set_matplotlib_formats
from matplotlib.font_manager import fontManager
ROOT=Path(__file__).resolve().parents[1]
SUMMARY=json.loads((ROOT/'results/summary.json').read_text())['questions']
MICE=[json.loads((ROOT/'results'/f'm{i:02d}.json').read_text()) for i in range(1,19)]
COLORS=['#16605d','#92502e','#343434']
def style():
    set_matplotlib_formats('png')
    family='Helvetica Neue' if any(f.name=='Helvetica Neue' for f in fontManager.ttflist) else 'DejaVu Sans'
    mpl.rcParams.update({'font.family':family,'font.size':10,'axes.titlesize':13,'axes.titlelocation':'left',
                         'axes.titleweight':'medium','text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'figure.dpi':115,
                         'figure.figsize':(7.6,3),'figure.constrained_layout.use':True,'savefig.facecolor':'white'})
def table(headers,rows):
    def cell(v):return escape(str(v))
    head=''.join(f'<th style="text-align:left;border-bottom:1px solid #000;padding:5px 10px">{cell(v)}</th>' for v in headers)
    body=''.join('<tr>'+''.join(f'<td style="padding:5px 10px;border-bottom:1px solid #d8d8d4">{cell(v)}</td>' for v in row)+'</tr>' for row in rows)
    display(HTML(f'<table style="border-collapse:collapse;font:13px Helvetica Neue,Helvetica,Arial,sans-serif;color:#000;background:white"><thead>{head}</thead><tbody>{body}</tbody></table>'))
def load_units(mouse):
    with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz') as f:
        u=dict(f)
    duration=u['n_samples'].item()/500
    trains=np.split(u.pop('spike_times'),u['spike_times_index'][:-1])
    return u,[t[(t>=0)&(t<duration)] for t in trains],duration
def lfp(mouse,area,rank=1):
    with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}_lfp.npz') as f:return f[f'a{area}c{rank}']
def diag(key):return np.asarray([d['diagnostics'][key] for d in MICE],float)
def evidence(qnum):
    row=SUMMARY[qnum-1]
    from content import fmt
    table(['Group','Mean','Mouse-bootstrap 95% CI','Unit','Mice'],[
          [label,fmt(m,qnum),' – '.join(fmt(v,qnum) for v in ci),row['unit'],n]
          for label,m,ci,n in zip(row['labels'],row['means'],row['ci'],row['n'])])
    choice=row['labels'][row['choice']] if row['choice']<3 else 'Insufficient evidence (fourth option)'
    print(f'Q{qnum:02d} · {choice}')
def curves(x,labels,unit,title):
    x=np.asarray(x,float)
    fig,ax=plt.subplots(figsize=(7.5,3.2))
    for mouse in x:ax.plot(range(len(labels)),mouse,color='#a1aaa7',alpha=.58,linewidth=.8)
    ax.plot(range(len(labels)),np.nanmean(x,axis=0),'o-',color=COLORS[0],linewidth=2.8,label='Equal-mouse mean')
    ax.set(xticks=range(len(labels)),xticklabels=[v.replace(" → "," to ").replace(" ↔ "," and ") for v in labels],ylabel=unit,title=title);ax.legend(frameon=False);plt.show()
