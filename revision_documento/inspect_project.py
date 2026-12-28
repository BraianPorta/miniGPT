from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent / 'deps'))
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
import json

root = Path(__file__).resolve().parents[1]
d = Document(root / 'GPT2_arquitectura_tokenizacion_entrenamiento_inferencia-v2.docx')
lines = []
pi = ti = 0
for e in d.element.body:
    if e.tag.endswith('}p'):
        p = Paragraph(e, d)
        lines.append(f'P{pi} [{p.style.name}] {p.text}')
        pi += 1
    elif e.tag.endswith('}tbl'):
        lines.append(f'TABLE{ti} ' + json.dumps([[c.text for c in r.cells] for r in Table(e,d).rows], ensure_ascii=False))
        ti += 1
(root / 'revision_documento/original_extraido.txt').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
print('SECTIONS', [(s.page_width.inches,s.page_height.inches,s.top_margin.inches,s.bottom_margin.inches) for s in d.sections])
print('RUNS', [(i,[(r.text[:40],r.font.name,r.font.size.pt if r.font.size else None) for r in p.runs]) for i,p in enumerate(d.paragraphs[:17])])
print('IMAGES',len(d.inline_shapes))
import scipy.io
import h5py
print('TOKENIZER')
t = scipy.io.loadmat(root / 'tokenizer.mat', simplify_cells=True)['tokenizer']
for k,v in t.items():
    if k not in ['idToBytes','mergeLeft','mergeRight','trainingTokenIDs']:
        print(k,repr(v))
print('trainingTokenIDs',len(t['trainingTokenIDs']))
for f in [root/'miniGPT_trained.mat',*sorted((root/'checkpoints').glob('*.mat'))]:
    print('MAT', f.name)
    with h5py.File(f) as h:
        print('keys',list(h))
        for g in ['config','options','history']:
            if g in h:
                print(g)
                for k,v in h[g].items():
                    if isinstance(v,h5py.Dataset):
                        if v.dtype.kind in 'fiu':
                            a = v[()].ravel()
                            print(k, a.tolist() if len(a)<20 else {'size':len(a),'first':a[:3].tolist(),'last':a[-3:].tolist(),'min':float(a.min()),'max':float(a.max())})
                        else:
                            print(k,v.shape,v.dtype)
                    else:
                        print(k, 'GROUP',list(v))
