"""Diagnostic only. No optimizer or trained weights. Test actual E120 loss and MR hook."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"EXPERIMENT-120"))
import pilot as p
from beyond_tasks.eq_edit import Write


class Capture:
    def __init__(self,cut):
        self.cut=cut

    def apply(self,state,active,readout):
        self.before=state
        self.copy=state[1:2,-1]
        if self.cut:
            self.after=Write(torch.tensor([0]),torch.tensor([state.shape[1]-1]),self.copy).apply(state,active,readout)
        else:
            self.after=state
        return self.after


def grad(loss,values):
    return torch.autograd.grad(loss,values,retain_graph=True)


def check():
    torch.set_num_threads(2)
    torch.manual_seed(120)
    model=p.BeyondLoop(p.WORLD.symbols,p.ModelConfig(width=32,heads=2,layers=2)).eval()
    for n in (4,12):
        batch=p.WORLD.sample(torch.tensor([n,n]),torch.Generator().manual_seed(n))
        x,l,y=batch.tokens,batch.lengths,batch.answers
        logits=p.window(model,x,l)
        ce=F.cross_entropy(logits.transpose(1,2),y[:,None].expand(-1,5),reduction="none").mean(0)
        for mode in (False,True):
            loss,_,_=p.objective(logits,y,mode)
            coeff=logits.new_tensor([.5]+[.125]*4 if mode else [1.]+[0.]*4)
            ref=ce@coeff
            torch.testing.assert_close(loss,ref)
            torch.testing.assert_close(grad(loss,logits)[0],grad(ref,logits)[0])
        for cut in (False,True):
            hook=Capture(cut)
            _,states=model(x,l,rounds=n+4,return_eq=True,intervention={n:hook})
            out=model.readout(states[n-1:].transpose(0,1))
            torch.testing.assert_close(out[:,0],logits[:,0])
            torch.testing.assert_close(out[1],logits[1])
            main=F.cross_entropy(out[:1,0],y[:1])
            tail=F.cross_entropy(out[:1,1:].transpose(1,2),y[:1,None].expand(-1,4))
            g0=grad(main,hook.before)[0]
            assert g0[0,-1].norm()>0 and not g0[0,:-1].any()
            pre,post,w=grad(tail,(hook.before,hook.after,model.blocks[0].qkv.weight))
            assert not pre[1].any() and post[0,-1].norm()>0 and w.norm()>0
            assert pre[0,:-1].norm()>0
            assert bool(pre[0,-1].norm()==0)==cut
            if cut:
                assert torch.equal(hook.after[0,-1],hook.copy[0])
                assert torch.autograd.grad(tail,hook.copy,allow_unused=True)[0] is None
        print("PASS n",n,"loss weights, pre-write loss, EQ cut, receiver prefix, donor isolation, shared update")


if __name__=="__main__":
    check()
