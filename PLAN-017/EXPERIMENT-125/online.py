"""Small paired online baselines. CPU only. From an isolated copy: python -B online.py bit|reg."""
import csv, hashlib, json, math, os, random, sys, time
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from tasks import Data,cells

HERE=Path(__file__).resolve().parent


class Online(nn.Module):
    def __init__(self,task):
        super().__init__()
        self.reg=task=='reg'
        d,heads=(128,4) if self.reg else (64,2)
        self.slots=5 if self.reg else 2
        self.width=d
        self.addr=nn.Embedding(self.slots,d)
        self.code=nn.Embedding(3 if self.reg else 5,d)
        self.init=nn.Embedding(101,d) if self.reg else None
        self.block=nn.TransformerEncoderLayer(d,heads,2*d,dropout=0.,activation='gelu',
                                               norm_first=True,batch_first=True)
        self.gate=nn.Linear(d,d)
        nn.init.constant_(self.gate.bias,-2.)
        self.cand=nn.Linear(d,d)
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,100 if self.reg else 2))
    def forward(self,x,init,trace=False,clear=None):
        batch=x.shape[0]
        if self.reg:
            h=self.init(torch.cat((init,torch.full_like(init[:,:1],100)),1))
            pos=torch.arange(5)
            role=(x[:,:,0,None]==pos).long()+2*(x[:,:,1,None]==pos).long()
            tokens=self.code(role)
        else:
            h=x.new_zeros(batch,2,self.width,dtype=torch.float)
            tokens=self.code(x)[:,:,None,:]
        obs=[]
        for j,i in enumerate(tokens.unbind(1)):
            if j==clear: h=torch.zeros_like(h)
            f=self.block(h+i+self.addr.weight)
            h=torch.lerp(h,self.cand(f),self.gate(f).sigmoid())
            if trace or not self.reg: obs.append(self.out(h[:,:4] if self.reg else h[:,1]))
        if self.reg and not trace: return self.out(h[:,:4])
        return torch.stack(obs,1)


def tensors(rows):
    return [torch.tensor([r[key] for r in rows]) for key in ('x','init','y')]


@torch.no_grad()
def evaluate(model,rows,check):
    model.eval()
    n=Counter()
    for offset in range(0,len(rows),64):
        block=rows[offset:offset+64]
        x,init,y=tensors(block)
        logits=model(x,init,True)
        assert torch.isfinite(logits).all()
        pred=logits.argmax(-1).tolist()
        if check and not offset:
            cut=block[0]['cut']
            assert all(r['cut']==cut for r in block)
            cleared=model(x,init,True,cut)
            assert torch.equal(cleared[::2,cut:],cleared[1::2,cut:])
        for j,(r,p) in enumerate(zip(block,pred)):
            a=r.get('a',0);d=r.get('d',0)
            truth=r['new'] if j%2 else r['old']
            if model.reg:
                value=p[-1][d]
                n['depth']+=r['chain']
                n['slots_ok']+=sum(v==t for v,t in zip(p[-1],r['y']))
                n['all_ok']+=p[-1]==r['y']
                n['initial_guess_ok']+=r['init'][d]==truth
                n['initial_a_ok']+=r['init'][a]==truth
                seq=[h[a]==truth for h in p[r['cut']-1:-3]]
                assert len(seq)==1+3*r['w']
                n['early']+=seq[0]
                n['lost']+=seq[0] and not seq[-1]
                n['late']+=not seq[0] and seq[-1]
                n['pre']+=seq[-1]
                n['pre_ok_final_wrong']+=seq[-1] and value!=truth
                n['pre_bad_final_ok']+=not seq[-1] and value==truth
                n['one_op']+=sum(p[t][dst]==r['history'][t][dst] for t,(_,dst) in enumerate(r['x']) if dst<4)
                n['one_total']+=sum(dst<4 for _,dst in r['x'])
            else:
                pos=r['pos']
                value=p[pos]
                scores=[a==b for a,b in zip(p,r['y']) if b>=0]
                n['queries']+=len(scores);n['query_ok']+=sum(scores)
                n['all_ok']+=all(scores)
                n['last_ok']+=scores[-1]
                n['recent_bit_ok']+=r['x'][pos-1]%2==truth
            correct=value==truth
            if j%2:
                n['update']+=correct
                n['pair']+=first and correct
                n['old_on_update']+=value==r['old'] and r['old']!=r['new']
            else:
                first=correct
                n['keep']+=correct
                n['new_on_keep']+=value==r['new'] and r['old']!=r['new']
            n['examples']+=1
    n['pairs']=n['examples']//2
    return dict(n)


def main(task):
    assert task in ('bit','reg') and __debug__
    out=HERE/task
    out.mkdir()
    started=time.time()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    rng=random.Random(17)
    model=Online(task)
    data=Data(task)
    lens=[4,5,6,7,8] if model.reg else [16,32]
    sizes=[1648,1632,1632,1632,1648] if model.reg else [4096]*2
    train=[data.group('train',n,L) for L,n in zip(lens,sizes)]
    assert sum(map(len,train))==16384
    valid=[data.group('val',512//len(lens)+int(i<512%len(lens)),L) for i,L in enumerate(lens)]
    steps=2000 if model.reg else 1000
    optim=torch.optim.AdamW(model.parameters(),lr=.0003)
    q=[];work=0
    with (out/'steps.csv').open('x') as f:
        writer=csv.writer(f)
        writer.writerow(['step','loss','norm','lr','examples_rounds'])
        for step in range(1,steps+1):
            if not q:
                for group in train:
                    ids=list(range(0,len(group),2));rng.shuffle(ids)
                    q.extend([[group[j+u] for j in ids[i:i+16] for u in range(2)] for i in range(0,len(ids),16)])
                rng.shuffle(q)
            x,init,y=tensors(q.pop())
            work+=len(x)*x.shape[1]
            lr=.0003*(step/50 if step<50 else .5*(1+math.cos(math.pi*(step-50)/(steps-50))))
            optim.param_groups[0]['lr']=lr
            optim.zero_grad(set_to_none=True)
            logits=model(x,init)
            loss=nn.functional.cross_entropy(logits.flatten(0,-2),y.flatten())
            assert torch.isfinite(loss)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            writer.writerow([step,loss.item(),norm.item(),lr,work])
            if step%100==0: print(task,step,loss.item(),round(time.time()-started,1),flush=True)
    weights=out/'last.pt'
    torch.save(dict(model=model.state_dict(),optimizer=optim.state_dict(),step=steps),weights)
    rows=[]
    for l,group in zip(lens,valid):
        rows.append(dict(split='val',length=l,w=-1,k=-1,style='mixed',**evaluate(model,group,False)))
    print('val',[(r['length'],r['pair'],r['pairs']) for r in rows],flush=True)
    for L,w,k,style in cells(task):
        group=data.group('test',256,L,w,k,style)
        if task=='reg' and (L,w,k)==(16,6,0):
            if style=='normal': reference=group
            else:
                for x,y in zip(reference,group):
                    assert x['init']==y['init'] and x['x'][:x['cut']]==y['x'][:y['cut']]
                    assert x['x'][-3:]==y['x'][-3:] and x['y'][x['d']]==y['y'][y['d']]
        rows.append(dict(split='test',length=L,w=w,k=k,style=style,**evaluate(model,group,True)))
    with (out/'scores.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    meta=dict(task=task,seed=17,torch=torch.__version__,cpu_threads=2,steps=steps,
        examples_rounds=work,parameters=sum(p.numel() for p in model.parameters()),
        checks=data.checks,rejects=data.rejects,seconds=time.time()-started,
        files={file.name:hashlib.sha256(file.read_bytes()).hexdigest()
               for file in (weights,out/'steps.csv',out/'scores.csv',HERE/'tasks.py',Path(__file__))})
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('PASS',task,len(rows),meta['seconds'])


if __name__=='__main__':
    main(sys.argv[1])
