"""Save true preceding model-update flags separately from the injected change."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from run_experiments import *
@torch.no_grad()
def main():
    for group in ['C','D']:
        for seed in [42,1234,2025]:
            m,c,info=load_model(group,seed)
            for n in [32,128]:
                for split in ['fit','development','evaluation']:
                    p=ROOT/'raw'/f'{group}_{seed}_n{n}_{split}_prior.npz'
                    if p.exists():continue
                    d=dataset(n,split);flags=[]
                    for first in range(0,len(d['target']),8):
                        ids=np.arange(first,min(first+8,len(d['target'])));hist,_=natural(m,batch(d,ids));t=d['target'][ids];ix=np.arange(len(ids));flags.extend((hist[4][0].argmax(-1)[ix,t]!=hist[3][0].argmax(-1)[ix,t]).numpy().tolist())
                    np.savez_compressed(p,previous_model_parent_change=np.array(flags));print('PRIOR_DONE',p.name,flush=True)
            assert digest(m)==info['weights_sha256']
if __name__=='__main__':main()
