"""Fill the official local AcroForm. Group its orphan radio siblings under each question."""
import textwrap
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (ArrayObject,BooleanObject,DecodedStreamObject,DictionaryObject,
                           FloatObject,NameObject,NumberObject,TextStringObject)
from run import ROOT
N=NameObject

def radio_appearance(writer,w,checked=False):
    rect=w['/Rect']
    stream=DecodedStreamObject()
    outline=b'q 0.3 G 0.7 w 2 3 12 12 re S '
    mark=b'0 G 1.6 w 4 9 m 7 6 l 12 13 l S ' if checked else b''
    stream.set_data(outline+mark+b'Q')
    stream.update({N('/Type'):N('/XObject'),N('/Subtype'):N('/Form'),N('/BBox'):ArrayObject([NumberObject(0),NumberObject(0),FloatObject(rect[2]-rect[0]),FloatObject(rect[3]-rect[1])])})
    return writer._add_object(stream)

def fill(questions,texts,fmt):
    reader=PdfReader(ROOT/'source/questionnaire.pdf')
    out=PdfWriter();out.clone_document_from_reader(reader)
    af=out.root_object['/AcroForm']; roots=af['/Fields']
    expected={}; choices={}
    for row,info in zip(questions,texts):
        q=row['q'];page=out.pages[q-1];widgets=page['/Annots'];radio=widgets[:4]
        oldtop=roots.index(radio[0])
        name=f'q{q}choice'
        parent=DictionaryObject({N('/T'):TextStringObject(name),N('/FT'):N('/Btn'),
                                 N('/Ff'):NumberObject(49152),N('/Kids'):ArrayObject(radio)})
        pref=out._add_object(parent);roots[oldtop]=pref
        for j,ref in enumerate(radio):
            w=ref.get_object()
            normal=w['/AP']['/N']
            on=next(k for k in normal if k!='/Off')
            normal[N('/Off')]=radio_appearance(out,w)
            normal[on]=radio_appearance(out,w,checked=True)
            for key in ('/T','/V','/DV','/Ff','/FT'):
                w.pop(key,None)
            w[N('/Parent')]=pref
            w[N('/AS')]=on if j==row['choice'] else N('/Off')
            if j==row['choice']:
                parent[N('/V')]=on;choices[name]=str(on)
        flat=[]
        units=['Hz','uV^2','events/min','abs(r)','abs(Im coh.)','1e-3 log ratio','% of units','1e-3 PPC','log2 rate ratio','ms','bits/trial','% balanced acc.','dimensions','modularity Q','norm. entropy']
        for m,ci in zip(row['means'],row['ci']):
            flat.extend([fmt(m,q),' - '.join(fmt(v,q) for v in ci),units[q-1]])
        method=(info['method']+' '+info['reading']+' '+info['form_note'])
        translations=str.maketrans({'µ':'u','²':'^2','⁻':'-','³':'3','×':'x','↔':'<->','→':'->','–':'-','−':'-','’':"'",'₂':'2','τ':'tau','≥':'>=','≤':'<='})
        method=method.translate(translations)
        flat.append('\n'.join(textwrap.wrap(method,98)))
        fields={}
        for j,(ref,value) in enumerate(zip(widgets[4:],flat)):
            w=ref.get_object();k=w['/T'];w[N('/Q')]=NumberObject(0 if j==9 else 1)
            w[N('/DA')]=TextStringObject('/Helv 9 Tf 0 g')
            fields[k]=value;expected[k]=value
        out.update_page_form_field_values(page,fields,auto_regenerate=False)
    af[N('/NeedAppearances')]=BooleanObject(False)
    target=ROOT/'output/pdf/con2phys-questionnaire.pdf'
    with target.open('wb') as f:out.write(f)
    p=PdfReader(target);fields=p.get_fields()
    assert len(fields)==615
    for k,v in {**expected,**choices}.items():assert fields[k]['/V']==v,(k,v)
    for row,page in zip(questions,p.pages):
        for i,ref in enumerate(page['/Annots']):
            w=ref.get_object();assert w['/AP']['/N']
            if i<4:
                assert w['/Parent']['/V']==choices[f'q{row["q"]}choice']
                assert (w['/AS']!='/Off')==(i==row['choice'])
                assert w['/AS'] in w['/AP']['/N']
            else:assert w['/V']==expected[w['/T']]
    for page in p.pages[15:]:
        for ref in page['/Annots']:
            w=ref.get_object();assert w.get('/AS','/Off')=='/Off' and w.get('/V','/Off') in ('/Off',None)
    return target
