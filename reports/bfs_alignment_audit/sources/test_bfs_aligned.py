"""Checks the migrated architecture, fixed corpus and padded trajectories."""
import copy
import json
import tempfile
import time
from pathlib import Path
import torch
from clrs_bfs_aligned import Model,fixed_data,batch,train_loss

torch.set_num_threads(2)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type=='cuda': torch.cuda.set_per_process_memory_fraction(.22)
with tempfile.TemporaryDirectory() as tmp:
    data=fixed_data(32,33,44551,Path(tmp)/'small.pt')
    cached=fixed_data(32,33,44551,Path(tmp)/'small.pt')
    assert all(torch.equal(data[k],cached[k]) for k in data)
    order=torch.randperm(33)
    chunks=[order[i:i+32] for i in range(0,33,32)]
    assert len(chunks)==2 and sorted(torch.cat(chunks).tolist())==list(range(33))
    for group in 'ABC':
        torch.manual_seed(42); m=Model(group).to(device)
        assert m.architecture['pos_enc_type']=='DeBERTa'
        assert m.architecture['num_heads']==16
        assert m.architecture['num_layers']==(4 if group=='B' else 2)
        assert m.architecture['hidden_size']==(384 if group=='B' else 256)
        b=batch(data,chunks[0],device); changed=copy.deepcopy(b)
        for j,h in enumerate(b['lengths'].tolist()):
            changed['pi'][h:,j]=31; changed['reach'][h:,j]=1
        m.eval()
        torch.manual_seed(771); a=train_loss(m,b,1.)
        torch.manual_seed(771); c=train_loss(m,changed,1.)
        assert torch.allclose(a,c),'padding affects loss'
        del a,c
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
        start=time.time()
        m.train()
        for _ in range(10):
            opt.zero_grad(); loss=train_loss(m,b)
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(m.q.weight.grad).all()
            if group=='C': assert m.hidden_input.weight.grad.abs().sum()>0
            opt.step()
        if device.type=='cuda': torch.cuda.synchronize()
        seconds=(time.time()-start)/10
        m.eval()
        for n in [64,128]:
            d=fixed_data(n,2,44552,Path(tmp)/f'n{n}.pt')
            v=batch(d,torch.arange(2),device)
            with torch.no_grad():
                pl,rl,state=m.step(v,m.initial(v))
                assert pl.shape==(2,n,n) and rl.shape==(2,n)
        print(json.dumps(dict(group=group,checks='PASS',seconds_per_update=seconds,
                              train_count=33,batches=[32,1],ood_sizes=[64,128])),flush=True)
        del m,opt,b,changed
        if device.type=='cuda': torch.cuda.empty_cache()
print('ALIGNED_CHECKS_PASS',flush=True)
