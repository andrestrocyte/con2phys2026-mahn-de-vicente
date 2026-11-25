"""Cross-check source estimates, executed notebooks and the visible form selections."""
import hashlib
import json
import re
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
from pypdf import PdfReader
from evidence import ROOT, QUESTIONS, estimates


def group(key):
    if isinstance(key,(int,float)):
        return f'Area {int(key)}'
    return {'Trial start => Stim start':'Trial start → stimulus','Stim start => Outcome':'Stimulus → outcome',
            'Outcome => Trial end':'Outcome → trial end'}.get(key,key.replace('<->',' ↔ ').replace('=>',' → '))


def verify():
    summary=json.loads((ROOT/'authors/adv/results/rigorous/summary.json').read_text())
    pdf=PdfReader(ROOT/'docs/questionnaire.pdf')
    fields=pdf.get_fields()
    assert len(pdf.pages)==18 and len(QUESTIONS)==15
    source=pd.read_csv(ROOT/'data/estimates.csv')
    for x,page,a in zip(QUESTIONS,pdf.pages[:15],summary,strict=True):
        q=x['q']
        mm=json.loads((ROOT/f'authors/mm/results/q{q:02}.json').read_text())
        vals=source[source.q==q].set_index('Group')
        for r in mm['table']:
            key=group(next(iter(r.values())))
            np.testing.assert_allclose(vals.loc[key,['MM mean','MM low','MM high']].astype(float),
                                       [r[k] for k in ('mean','ci_low','ci_high')])
        np.testing.assert_allclose(vals.loc[a['labels'],['AdV mean','AdV low','AdV high']],
                                   np.array(a['variants'][a['primary']]['estimates'])[:,:3])
        data=estimates(x)
        for m in x['methods']:
            assert (ROOT/m['script']).is_file()
            panel=data[data.method==m['name']].set_index('group').loc[vals.index]
            np.testing.assert_allclose(panel[['value','lower','upper']],vals[[m['source']+' '+s for s in ('mean','low','high')]])
        doc=nbformat.read(ROOT/f'notebooks/q{q:02}.ipynb',as_version=4)
        nbformat.validate(doc)
        code=[c for c in doc.cells if c.cell_type=='code']
        assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in code)
        assert sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)>=3
        assert x['answer'] in doc.cells[0].source
        choice={'Area 1':0,'Area 2':1,'Area 3':2,'Stimulus → outcome':1,'Not enough data / no differences':3}[x['answer']]
        widgets=[r.get_object() for r in page['/Annots']]
        assert [i for i,w in enumerate(widgets[:4]) if w['/AS']!='/Off']==[choice]
        assert fields[f'q{q}choice']['/V']==widgets[choice]['/AS']
        for i,(_,r) in enumerate(vals.iterrows()):
            v=[r[x['form_source']+' '+s] for s in ['mean','low','high']]
            assert widgets[4+i*3]['/V']==f'{v[0]:.4g}'
            assert widgets[5+i*3]['/V']==f'{v[1]:.4g} to {v[2]:.4g}'
        assert all(w['/V'] for w in widgets[4:])
        assert x['detail'] in '\n'.join(c.source for c in doc.cells),q
    expected={chr(96+x['q'])+str(10*i+x[key]) for x in QUESTIONS
              for i,key in enumerate(('confidence','experience','consensus'))}
    checked=set()
    for page in pdf.pages[15:]:
        for ref in page['/Annots']:
            w=ref.get_object()
            assert fields[w['/T']]['/V']==w['/AS']==w['/V']
            assert w['/AS'] in w['/AP']['/N']
            if w['/AS']=='/Yes':
                checked.add(w['/T'])
    assert checked==expected
    for line in (ROOT/'provenance/adv.sha256').read_text().splitlines():
        sha,path=line.split('  ',1)
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
    for path in [ROOT/'README.md',ROOT/'ANSWERS.md',ROOT/'docs/methods.md',ROOT/'docs/walkthroughs.md']:
        for url in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if not url.startswith(('https://','http://')):
                assert (path.parent/url).exists(),url
    print('Verified 15 forms, 45 questionnaire ratings, 15 executed notebooks and both sets of numerical estimates.')


if __name__=='__main__':
    verify()
