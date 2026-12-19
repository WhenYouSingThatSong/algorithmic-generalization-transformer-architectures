"""Interventions from 109 and 107; only t<H. Run from repository root."""
from fixed import *
from roles_v2 import candidate, number
from bias import batches, decisions, intact, reference
from patch import block
from stage1_data import collate
from functools import partial
from collections import Counter, defaultdict
import numpy as np
import csv, sys, time

torch.set_float32_matmul_precision("high")
ARMS=('C','D1','D3')
assert sha(ROOT/'plan016-h109-v1/roles_v2.py')=='9a92e9443f3463030e85263f13b92543140b01c6ddd46b2c2a20a2f976b67cc5'
assert sha(ROOT/'plan016-mech107/patch.py')=='e4e899399ba6cc69e9a10a77054e05adac20b0d9804d8cccbe66acabf9aca066'
assert sha(ROOT/'plan016-mech107/bias.py')=='9a640855e7b2729302ef1f2a9dbe668ec53ce2f6585742f3a6aa98d5fb94d1b6'


def traces(sd,sp,arm,digest):
    if arm!='D3':
        return reference(arm[0],sd,sp,digest)
    path=ROOT/f'plan016-supervision113-v2/runs/D3-short-{sd}'/sp
    rec=json.loads((path/'done.json').read_text())
    assert rec['checkpoint']==digest and sha(path/'FR.npz')==rec['files']['FR.npz']
    return np.load(path/'FR.npz')


def natural(es,ys,acc):
    for i,e in enumerate(es):
        goal=e.distance[1:e.depth+1].astype(int)
        mask=np.arange(goal.shape[1])!=e.source
        for a,y in ys.items():
            z=y[:e.depth,i,:len(mask)]
            ok=(z==goal)
            end=ok[-1]
            prior=ok[-2]
            perfect=ok.all(0)
            for k,m in [('all',mask),('both_prior',mask & (ys['D1'][e.depth-2,i,:len(mask)]==goal[-2])
                                                       & (ys['D3'][e.depth-2,i,:len(mask)]==goal[-2]))]:
                acc['H',k,a].update(n=int(m.sum()),right=int(end[m].sum()),
                    first=int((ok[:-1].all(0)&~end&m).sum()),
                    relapse=int((~ok[:-1].all(0)&prior&~end&m).sum()),
                    continued=int((~prior&~end&m).sum()),
                    recovered=int((~prior&end&m).sum()),perfect=int((perfect&m).sum()),
                    prior=int((prior&m).sum()))
            assert (goal[-1]==goal[-2]).all()
            nxt=goal[1:]
            old=goal[:-1]
            for k,c in [('new',(old<0)&(nxt>=0)),('hold',(old>=0)&(old==nxt)),
                        ('down1',(old>=0)&(old-nxt==1)),('downMore',(old>=0)&(old-nxt>1))]:
                keep=c&mask
                common=keep.copy()
                for y2 in ys.values():
                    common &= y2[:e.depth-1,i,:len(mask)]==old
                for scope,subset in [('all',keep),('common',common)]:
                    acc['natural_'+scope,k,a].update(n=int(subset.sum()),right=int(ok[1:][subset].sum()),
                        old=int((z[1:][subset]==old[subset]).sum()),miss=int((z[1:][subset]<0).sum()))


def single(m,x,fields,r,h,h0,v,u,mask_bad):
    rows=torch.arange(len(v),device='cuda')
    scope=torch.zeros_like(x.valid)
    scope[rows,v]=True
    inc=torch.zeros_like(scope)
    r0,p=x.edge_mask[rows,v].nonzero(as_tuple=True)
    inc[r0,x.neighbors[r0,v[r0],p]]=True
    assert not (inc&scope).any()
    layout=m._layout(x)
    def step(d,hh):
        o=m._step(x,(d,r,hh),layout)
        assert torch.isfinite(o.distance_logits).all() and torch.isfinite(o.reach_logit).all()
        return number(o)[rows,v]
    clean=m.fields_from_distance(fields,r)
    bad=fields.clone()
    bad[rows[mask_bad],u[mask_bad]]-=1
    inputs=m.fields_from_distance(bad,r)
    base=step(inputs,h)
    pred={'intact':base}
    for tag,where in [('self',scope),('in',inc)]:
        pred[tag]=step(inputs,torch.where(where.unsqueeze(-1),h0,h))
    if mask_bad.any():
        before=[layer.forward for layer in m.layers]
        ctx={'sel':scope,'capture':True,'tag':'ref'}
        for j,layer in enumerate(m.layers,1):
            layer.forward=partial(block,layer,'L'+str(j),ctx)
        try:
            pure=step(clean,h)
            assert torch.equal(pure[~mask_bad],base[~mask_bad])
            ctx.update(other=ctx.copy(),capture=False,tag='noop')
            assert torch.equal(step(inputs,h),base)
            pred['clean']=pure
            for tag in ['L1A','L1V','L2A','L2V']:
                ctx['tag']=tag
                pred[tag]=step(inputs,h)
                assert torch.equal(pred[tag][~mask_bad],base[~mask_bad])
        finally:
            for layer,func in zip(m.layers,before):
                layer.forward=func
    return {k:v.cpu().tolist() for k,v in pred.items()}

def events(es):
    out=[]
    for i,e in enumerate(es):
        for t in range(2,e.depth):
            for _,k,v,u,d,z,stable in candidate(e,t):
                if k!='unchanged':
                    out.append((i,t,k,v,u,d,z,stable,e.distance[t-1,v]!=d))
    return out


def observe(es,cases,models,ys,states,tot,sites):
    ix,t,kind,v,u,d,z,steady,changed=zip(*cases)
    b=collate([es[i] for i in ix]).to('cuda')
    step,idx,nodes,donors=[torch.tensor(x,device='cuda') for x in (t,ix,v,u)]
    label,valid,_=b.target(step)
    bad=donors>=0
    result={}
    for a,m in models.items():
        h=states[a]
        n=b.inputs.valid.shape[1]
        result[a]=single(m,b.inputs,label,valid.float(),h[step-1,idx,:n],h[step-2,idx,:n],
                         nodes,donors,bad)
    for j,(i,r,k,node,donor,old,goal,stable,new) in enumerate(cases):
        common=all(y[r-1,i,node]==old for y in ys.values())
        parts=['all']
        if common:
            parts.extend(['common','recent' if new else 'stable' if stable else 'other'])
        row=[es[i].seed,r,k,node,donor,old,goal,parts[-1]]
        for a,ps in result.items():
            base=ps['intact'][j]
            for mode in ['intact','self','in','clean','L1A','L1V','L2A','L2V']:
                if k!='reject1' and mode not in ['intact','self','in']:
                    row.append('')
                    continue
                q=ps[mode][j]
                row.append(q)
                for part in parts:
                    tot[k,part,mode,a].update(n=1,right=int(q==goal),old=int(q==old),miss=int(q<0),
                        lost=int(q!=goal and base==goal),gain=int(q==goal and base!=goal))
        sites.append(row)


def table(path,cols,data):
    with path.open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols)
        w.writerows(data)


@torch.inference_mode()
def run(sd,sp,smoke):
    start=time.time()
    models={}
    db={}
    for a in ARMS:
        m,digest=frozen(sd,a)
        models[a]=m.cuda().requires_grad_(False)
        db[a]=traces(sd,sp,a,digest)
    tab=defaultdict(Counter)
    nat=defaultdict(Counter)
    allsites=[]
    for bi,es,b in batches(sp):
        states={}
        ys={}
        for a,m in models.items():
            x=b.inputs
            layout=m._layout(x)
            s=m.initial_state(x)
            rec=[]
            h=[]
            for _ in range(max(e.depth for e in es)):
                o=m._step(x,s,layout)
                s=o.state
                h.append(s[2])
                rec.append(decisions(o))
            intact(es,rec,db[a],False)
            states[a]=torch.stack(h)
            assert torch.isfinite(states[a]).all()
            y=torch.stack(rec).cpu().numpy()
            ys[a]=np.where(y[...,1]>0,y[...,0].astype(int),-1)
        natural(es,ys,nat)
        cases=events(es)
        for j in range(0,len(cases),96):
            observe(es,cases[j:j+96],models,ys,states,tab,allsites)
        if smoke:break
    for dbase in db.values():dbase.close()
    for (k,p,mode,a),row in tab.items():
        base=tab[k,p,'intact',a]
        assert row['n']==base['n']==tab[k,p,mode,'C']['n']
        assert row['right']-base['right']==row['gain']-row['lost']
        if k=='reject1':assert row['old']==row['right']
    for a in ARMS:
        r=nat['H','all',a]
        assert r['n']==r['right']+r['first']+r['relapse']+r['continued']
        if not smoke: assert r['n']=={'sparse':11230,'depth20':46618}[sp]
    print(sd,sp,len(allsites),[nat['H','all',a]['right'] for a in ARMS],round(time.time()-start,2),flush=True)
    if not smoke:
        table(Q/f'sites-{sd}-{sp}.csv',['graph','t','kind','node','donor','old','goal','part']+
              [a+'_'+v for a in ARMS for v in ('intact','self','in','clean','L1A','L1V','L2A','L2V')],allsites)
        for name,book,keys in [('natural',nat,['phase','part','arm']),('probe',tab,['kind','part','mode','arm'])]:
            cols=sorted(set().union(*(set(v) for v in book.values())))
            table(Q/f'{name}-{sd}-{sp}.csv',['seed','split']+keys+cols,
                  [[sd,sp,*key,*(r[c] for c in cols)] for key,r in sorted(book.items())])


if __name__=='__main__':
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0).startswith('NVIDIA H100')
    print(torch.__version__,torch.cuda.get_device_name(0),torch.get_float32_matmul_precision(),flush=True)
    smoke=sys.argv[1]=='check'
    assert smoke or sys.argv[1]=='full'
    for seed in SEEDS[:1] if smoke else SEEDS:
        for sp in ('sparse','depth20'):
            run(seed,sp,smoke)
