"""Validate the intervention path and the no-change control on CPU."""
from bridge import *
@torch.no_grad()
def validate():
    _,es,b=next(each('sparse'))
    x=b.inputs
    for sd in SEEDS:
        for arm in 'CD':
            m,_=load(sd,arm)
            layout=m._layout(x)
            l=m.layers[1]
            native=l.forward
            ctx=dict(head=-1)
            custom=partial(layer,l,ctx)
            state=m.initial_state(x)
            for i in range(10):
                l.forward=native
                ref=m._step(x,state,layout)
                l.forward=custom
                for j in [-1]+(list(range(5)) if i==9 else []):
                    ctx['head']=j
                    out=m._step(x,state,layout)
                    if j==-1:ctx['ref']=ctx['att']
                    for a,z in zip((*out.state,out.distance_logits,out.reach_logit,out.pred_prob),
                                   (*ref.state,ref.distance_logits,ref.reach_logit,ref.pred_prob)):
                        assert torch.equal(a,z),(sd,arm,i,j)
                state=ref.state
            print(sd,arm,"PASS",flush=True)
if __name__=="__main__":validate()
