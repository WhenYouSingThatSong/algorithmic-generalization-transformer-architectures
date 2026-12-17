"""CPU plumbing checks only. Synthetic random model and labels, no research result."""
import csv, io
from replay import torch, run, evaluate, movement
from beyond_tasks.model import BeyondLoop, ModelConfig


@torch.inference_mode()
def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(18)
    model=BeyondLoop(24,ModelConfig(width=16,heads=2,layers=1)).eval()
    x=torch.randint(0,24,(512,4))
    h,z=run(model,x)
    assert torch.equal(movement(h[:,:1].expand_as(h)),torch.zeros(512,3))
    assert z[:,0].unique().numel()>1
    records=[dict(tokens=t,y=p[0],pred=dict(normal=p,hold=p)) for t,p in zip(x.tolist(),z.tolist())]
    out,trace=io.StringIO(),io.StringIO()
    evaluate(model,records,17,4,"hold","cpu",csv.writer(out),csv.writer(trace))
    rows=list(csv.reader(io.StringIO(out.getvalue())))
    assert len(rows)==11 and all(len(r)==13 for r in rows)
    assert int(rows[5][4])>0 and rows[5][4]==rows[7][4]==rows[9][4]
    assert len(trace.getvalue().splitlines())==3*int(rows[5][4])
    print("PASS synthetic replay, self write, same/other donor selection and counts")


if __name__=="__main__":
    smoke()
