"""Compare cached continuation against the native, uncached intervention."""
import torch, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"EXPERIMENT-120"))
from cpu import clean,tail,r
from beyond_tasks.model import BeyondLoop,ModelConfig

torch.set_num_threads(2)
torch.manual_seed(17)
with torch.inference_mode():
    m=BeyondLoop(24,ModelConfig(width=32,heads=2,layers=2)).eval()
    x=torch.randint(0,24,(96,12))
    h,y,full=clean(m,x)
    for donor in (h[:,0],h[:,0].roll(41,0)):
        a,b=r.run(m,x,donor)
        u,v=tail(m,x,h,full,donor)
        assert torch.equal(a,u) and torch.equal(b,v)
    print("PASS native/cached 3 batches, same and exchanged states")
