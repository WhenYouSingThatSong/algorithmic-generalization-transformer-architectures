import sys,torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as p
torch.set_num_threads(2)
for s in p.HASHES: model=p.load(s,Path("tmp/runs/plan012-runs"))
q=p.WORLD.sample(torch.tensor([2,5,8,12]),torch.Generator().manual_seed(8))
z=p.window(model,q.tokens,q.lengths)
y=model(q.tokens,q.lengths)
torch.testing.assert_close(z[:,0],y)
for i,n in enumerate(q.lengths.tolist()):
 out=model(q.tokens[i:i+1,:n],q.lengths[i:i+1],rounds=n+4)
 torch.testing.assert_close(z[i,4],out[0],rtol=1e-4,atol=1e-4)
loss=p.objective(z,q.answers,False)[0]
torch.testing.assert_close(loss,torch.nn.functional.cross_entropy(y,q.answers))
g=torch.autograd.grad(loss,z,retain_graph=True)[0]
assert not g[:,1:].any()
h=torch.autograd.grad(p.objective(z,q.answers,True)[0],z)[0]
assert h[:,1:].abs().sum()>0
print("PASS 3 checkpoint identities, mixed lengths, n and n+4, losses and gradients")
