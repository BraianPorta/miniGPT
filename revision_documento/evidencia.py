"""Extrae evidencia de los artefactos; no ejecuta ni reentrena MATLAB."""
from pathlib import Path
import sys, json, hashlib
sys.path.insert(0, str(Path(__file__).parent / 'deps'))
import h5py
import scipy.io
import numpy as np

root = Path(__file__).resolve().parents[1]
t = scipy.io.loadmat(root/'tokenizer.mat', simplify_cells=True)['tokenizer']
def encode(text):
    seq = [x+1 for x in text.encode('utf-8')]
    for i,(l,r) in enumerate(zip(t['mergeLeft'], t['mergeRight']),257):
        out=[]; j=0
        while j<len(seq):
            if j+1<len(seq) and seq[j]==l and seq[j+1]==r:
                out.append(i); j+=2
            else:
                out.append(seq[j]); j+=1
        seq=out
    return seq
b=(root/'data/corpus.txt').read_bytes()
raw=b.decode('utf-8'); lf=raw.replace('\r\n','\n')
saved=[int(x) for x in t['trainingTokenIDs']]
out={'corpus':{'disk_bytes':len(b),'disk_characters':len(raw),'lf_bytes':len(lf.encode()),'lf_characters':len(lf),'crlf_count':raw.count('\r\n'),'encoded_disk_with_eos':len(encode(raw))+1,'encoded_lf_with_eos':len(encode(lf))+1,'saved_tokenizer_sequence_matches_lf':saved==encode(lf)},'tokenizer':{k:int(t[k]) for k in ['numMerges','vocabSize','padID','bosID','eosID']},'sha256':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['data/corpus.txt','tokenizer.mat','main_train.m','training/trainMiniGPT.m','miniGPT_trained.mat']}}
with h5py.File(root/'miniGPT_trained.mat') as h:
    hist={k:v[()].ravel() for k,v in h['history'].items()}
    loss=hist['Loss']; g=hist['GradientNorm']; ema=[]
    for v in loss:
        ema.append(float(v) if not ema else 0.95*ema[-1]+0.05*float(v))
    out['training']={'iterations':len(loss),'initial_loss':float(loss[0]),'last_loss':float(loss[-1]),'minimum_loss':float(loss.min()),'minimum_iteration':int(np.argmin(loss))+1,'last_50_mean':float(loss[-50:].mean()),'clipped_steps':int((g>1).sum()),'configuration':{k:float(v[()].ravel()[0]) for k,v in h['config'].items()},'options_keys':list(h['options']),'history_keys':list(h['history']),'table':[{**{'iteration':i,'ema':ema[i-1],'ppl_ema':float(np.exp(ema[i-1]))},**{k:float(v[i-1]) for k,v in hist.items() if k!='Iteration'}} for i in [1,20,50,100,200,300,500,750,1000,1250,1500,1750,2000]]}
(root/'revision_documento/evidencia.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
