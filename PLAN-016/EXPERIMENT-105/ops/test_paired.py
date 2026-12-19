"""Extra CPU checks. No formal checkpoint or OOD selection."""
from pathlib import Path
import sys, copy, random
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker import torch, data, check, collate, tr, Policy, OldPolicy, CFG, LoopModel, START, manifest
from evaluate import verify_code
import stage1_train as original
from dataclasses import replace

verify_code()
ds=data("train")
batch=collate([ds[i] for i in range(32)])
torch.manual_seed(42)
model=LoopModel(CFG)
def trial(update, slack, forcing, policy, step):
    m=copy.deepcopy(model)
    opt,sch=tr.optimizer_for(m,.001,6250)
    diag={}
    result=update(m,batch,opt,sch,slack,teacher_prob=forcing,teacher_rng=random.Random(42),
                  diagnostics=diag,transfers=policy.prepare(batch,step,slack) if policy else None)
    return (result,diag),m
for s,f in [(0,.5),(20,.5),(0,0),(20,0)]:
    one,a=trial(tr.train_update,s,f,Policy(42,"C","none" if s==0 else "long"),START-1)
    two,b=trial(tr.train_update,s,f,Policy(42,"D","none" if s==0 else "long"),START-1)
    check(one==two and all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters())),"pre-intervention")
for f in [0,.5]:
    one,a=trial(tr.train_update,20,f,Policy(42,"D","long"),START if not f else 1)
    two,b=trial(original.train_update,20,f,OldPolicy(42),START if not f else 1)
    check(one==two and all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters())),"legacy long path")
print("PASS paired C/D through one update before intervention (TF and FR), plus legacy long-path equivalence")
