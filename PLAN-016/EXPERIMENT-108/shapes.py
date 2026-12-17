"""Count candidate parameter budgets on the meta device. Never initializes a trained model."""
from stage1_model import LoopModel,LocalBlock,ModelConfig
from torch import nn
import torch
with torch.device('meta'):
    for layers,d,heads in [(2,256,4),(2,256,8),(4,192,4),(4,192,8),(4,184,8)]:
        cfg=ModelConfig(arm="C",distance_head_type="classification",d_model=d,n_heads=heads,layers_per_round=2)
        m=LoopModel(cfg)
        if layers>2:m.layers.extend([LocalBlock(cfg) for _ in range(layers-2)])
        def size():
            return sum(p.numel() for p in m.parameters())
        default=size()
        m.pred_q=nn.Linear(d,64);m.pred_k=nn.Linear(d,64)
        # patch of q,k widths also requires using the actual key width for scaling.
        print(layers,d,heads,d//heads,default,size())
