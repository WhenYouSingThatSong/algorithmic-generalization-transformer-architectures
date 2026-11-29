"""Explicit oracle-assisted delayed freeze from the true first correct target state."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from run_experiments import *
@torch.no_grad()
def main():
    for group in ['C','D']:
        for seed in [42,1234,2025]:
            m,c,info=load_model(group,seed)
            for n in [32,128]:
                path=ROOT/'raw'/f'{group}_{seed}_n{n}_true_first_freeze.npz'
                if path.exists():continue
                d=dataset(n,'evaluation');ids=np.arange(8);b=batch(d,ids);t=d['target'][ids];ix=torch.arange(8);tt=torch.tensor(t);allresults=[];firsts=[];freeze_times=[]
                for delay in [-1,1,2,4]:
                    state=m.initial(b);measures=[measure(state,b,d['distance'][ids],t)];first=np.full(8,99);first[measures[0]['target_valid']]=0;frozen=np.zeros(8,bool);cache=torch.zeros_like(state[2][ix,tt]);when=np.full(8,-1)
                    for loop in range(1,13):
                        if delay>0:
                            due=(first+delay==loop-1)&~frozen;cache[due]=state[2][ix,tt][due];frozen|=due;when[due]=loop-1
                            state=clone(state);state[2][ix[frozen],tt[frozen]]=cache[frozen]
                        state=m.feedback(*m.step(b,state));measures.append(measure(state,b,d['distance'][ids],t));new=(first==99)&measures[-1]['target_valid'];first[new]=loop
                    allresults.append({k:np.stack([v[k] for v in measures],1) for k in measures[0]});firsts.append(first);freeze_times.append(when)
                arr={k:np.stack([r[k] for r in allresults]) for k in allresults[0]};arr.update(delays=np.array([-1,1,2,4]),first_correct=np.stack(firsts),freeze_state_loop=np.stack(freeze_times),graph_index=ids,target=t)
                np.savez_compressed(path,**arr);print('TRUE_FIRST_FREEZE_DONE',group,seed,n,flush=True)
            assert digest(m)==info['weights_sha256']
    (ROOT/'raw/TRUE_FIRST_FREEZE_DONE.json').write_text(json.dumps(dict(models=6,settings=12,oracle_assisted=True,weights_unchanged=True)))
if __name__=='__main__':main()
