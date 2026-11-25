"""Write joint choices, numerical results and confidence into the organizer's form."""
import csv
import json
import textwrap
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (ArrayObject, BooleanObject, DecodedStreamObject, DictionaryObject,
                           FloatObject, NameObject as N, NumberObject, TextStringObject)

ROOT = Path(__file__).resolve().parents[1]
SHORT_UNITS = ['Hz','uV^2','events/min','Pearson r','wPLI^2','net TRGC','% of units','PPC','log-log slope',
               'ms','bits/trial','% balanced recall','dimensions','excess Q*','normalized LZc']


def appearance(pdf, widget, checked):
    box = widget['/Rect']
    w, h = float(box[2]-box[0]), float(box[3]-box[1])
    size = min(w,h)-2
    y = (h-size)/2
    stream = DecodedStreamObject()
    marks = f'1 {y} {size} {size} re S '
    if checked:
        marks += f'1.6 w 2 {y+size*.45} m {size*.43} {y+size*.20} l {size*.94} {y+size*.85} l S '
    stream.set_data(('q 0 G 0.65 w '+marks+'Q').encode())
    stream.update({N('/Type'):N('/XObject'),N('/Subtype'):N('/Form'),
                   N('/BBox'):ArrayObject([FloatObject(n) for n in (0,0,w,h)])})
    return pdf._add_object(stream)


def plain(text):
    return text.translate(str.maketrans({'→':'to','−':'-','–':'-','’':"'",'µ':'u','²':'^2','·':'-','↔':'-'}))


def main():
    questions = json.loads((ROOT/'data/questions.json').read_text())
    with (ROOT/'data/estimates.csv').open() as f:
        estimates = list(csv.DictReader(f))
    pdf=PdfWriter(clone_from=ROOT/'authors/adv/source/questionnaire.pdf')
    form=pdf.root_object['/AcroForm']
    fields=form['/Fields']
    for x,page in zip(questions,pdf.pages):
        q=x['q']
        widgets=page['/Annots']
        radios=widgets[:4]
        choice={'Area 1':0,'Area 2':1,'Area 3':2,'Stimulus → outcome':1,
                'Not enough data / no differences':3}[x['answer']]
        parent=DictionaryObject({N('/T'):TextStringObject(f'q{q}choice'),N('/FT'):N('/Btn'),
                                 N('/Ff'):NumberObject(49152),N('/Kids'):ArrayObject(radios)})
        ref=pdf._add_object(parent)
        fields[fields.index(radios[0])]=ref
        for j,r in enumerate(radios):
            w=r.get_object()
            states=w['/AP']['/N']
            on=next(k for k in states if k!='/Off')
            states[on]=appearance(pdf,w,True)
            states[N('/Off')]=appearance(pdf,w,False)
            for k in ['/T','/V','/DV','/FT','/Ff']:
                w.pop(k,None)
            w[N('/Parent')]=ref
            w[N('/AS')]=on if j==choice else N('/Off')
            if j==choice:
                parent[N('/V')]=on
        values=[]
        source=x['form_source']
        for row in [r for r in estimates if int(r['q'])==q]:
            mean,lo,hi=(float(row[source+' '+k]) for k in ['mean','low','high'])
            values.extend([f'{mean:.4g}',f'{lo:.4g} to {hi:.4g}',SHORT_UNITS[q-1]])
        paragraphs = [x['reason'], x['detail'], x['check']]
        table_notes = {4: 'The table reports signed correlations.', 6: 'The table reports the net directional field scores.',
                       10: 'The table reports the single-cell estimates.', 11: 'The table gives within-mouse gains in bits per trial.',
                       12: 'The table gives mean recall for the complete segments.', 14: 'The table gives the signed scores after subtraction of the simulated baseline.'}
        if q in table_notes:
            paragraphs[-1] += ' '+table_notes[q]
        values.append('\n\n'.join('\n'.join(textwrap.wrap(plain(t),104)) for t in paragraphs))
        fields_to_set={}
        for r,value in zip(widgets[4:],values,strict=True):
            w=r.get_object()
            w[N('/DA')]=TextStringObject('/Helv 9 Tf 0 g')
            fields_to_set[w['/T']]=value
        pdf.update_page_form_field_values(page,fields_to_set,auto_regenerate=False)
    checks = {chr(96+x['q']) + str(offset+x[key]) for x in questions
              for offset,key in [(0,'confidence'),(10,'experience'),(20,'consensus')]}
    for page in pdf.pages[15:]:
        for r in page['/Annots']:
            w=r.get_object()
            states=w['/AP']['/N']
            for k,marked in [('/Yes',True),('/Off',False)]:
                states[N(k)]=appearance(pdf,w,marked)
            state=N('/Yes' if w['/T'] in checks else '/Off')
            w[N('/AS')]=w[N('/V')]=state
    form[N('/NeedAppearances')]=BooleanObject(False)
    pdf.write(ROOT/'docs/questionnaire.pdf')


if __name__=='__main__':
    main()
