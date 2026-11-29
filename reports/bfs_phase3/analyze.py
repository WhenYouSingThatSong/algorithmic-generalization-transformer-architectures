"""Read-only semantic evaluation of frozen deep_v3 outputs. No model execution."""
import json, hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
SRC=ROOT/'reports/bfs_analysis_abc/deep_v3'
OUT=ROOT/'reports/bfs_phase3_v2'
OUT.mkdir(exist_ok=False)
data=torch.load(ROOT/'runs/bfs_paper_aligned_data/test_n128.pt',map_location='cpu',weights_only=True)['data']
adj=data['adj'].numpy()>0; source=data['s'].numpy().argmax(-1)
gt=data['out'].numpy(); rr=data['final_reach'].numpy()>.5
G,N=gt.shape; gi=np.arange(G)[:,None]; vi=np.arange(N)[None,:]
d=np.full((G,N),-1);d[np.arange(G),source]=0
for k in range(1,N):
    new=(adj & (d>=0)[:,:,None]).any(1)&(d<0)
    if not new.any():break
    d[new]=k
assert np.array_equal(rr,d>=0)

def check(p,r,target,reach,active):
    """Semantic validity at either terminal state or a hint boundary.
    active indicates nodes already discovered; inactive nodes must self-point.
    Full parent chains are explicitly followed without clamping repair.
    """
    inrange=(p>=0)&(p<N); safe=np.clip(p,0,N-1)
    local=inrange & adj[gi,safe,vi] & (d[gi,safe]==d-1) & (d[gi,safe]>=0)
    required=active&(d>0)
    local=np.where(required,local,inrange&(p==vi))
    cur=safe.copy();hit=cur==source[:,None]
    chainrange=inrange.copy()
    for _ in range(N):
        nxt=p[gi,cur];chainrange&=(nxt>=0)&(nxt<N)
        cur=np.clip(nxt,0,N-1);hit|=cur==source[:,None]
    parent=local & np.where(required,hit&chainrange,True)
    exact=p==target; reachok=r==reach
    valid=parent&reachok;canonical=exact&reachok
    # 0=Invalid, 1=Semantic noncanonical, 2=Exact; includes Reach.
    cls=np.where(canonical&valid,2,np.where(valid,1,0)).astype(np.int8)
    return dict(parent_exact=float(exact.mean()),parent_valid=float(parent.mean()),
        invalid_parent=float((~parent).mean()),reach=float(reachok.mean()),
        joint=float(canonical.mean()),exact_FS=float(canonical.all(1).mean()),
        semantic_FS=float(valid.all(1).mean()),chain_failure=int((required&~hit).sum()),
        locally_exact_but_chain_invalid=int((canonical&~valid).sum())),cls

def matrix(old,new):
    m=np.bincount((old*3+new).ravel(),minlength=9).reshape(3,3)
    assert m.sum()==G*N
    return dict(counts=m.tolist(),row_probability=np.divide(m,m.sum(1,keepdims=True),out=np.zeros((3,3),float),where=m.sum(1,keepdims=True)!=0).tolist(),row_denominator=m.sum(1).tolist(),
        invalid_to_valid=int(m[0,1:].sum()),valid_to_invalid=int(m[1:,0].sum()),
        noncanonical_to_canonical=int(m[1,2]),canonical_to_noncanonical=int(m[2,1]),invalid_to_exact=int(m[0,2]))

manifest={'dataset':hashlib.sha256((ROOT/'runs/bfs_paper_aligned_data/test_n128.pt').read_bytes()).hexdigest(),'trajectories':{}}
results=[]
for g in 'ABC':
 for seed in [42,1234,2025]:
    path=SRC/f'{g}_{seed}_trajectories.npz';manifest['trajectories'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    z=np.load(path);pp=z['parent'];pr=z['reach'];assert pp.shape==pr.shape==(13,G,N)
    rows=[];terminal_classes=[];hint_classes=[]
    for t in range(13):
        end,c=check(pp[t],pr[t],gt,rr,rr)
        ti=np.minimum(t,data['lengths'].numpy().astype(int)-1)
        hy=data['pi'].numpy()[ti,np.arange(G)];hr=data['reach'].numpy()[ti,np.arange(G)]>.5
        now,hc=check(pp[t],pr[t],hy,hr,hr)
        rows.append(dict(loop=t,terminal=end,hint_aligned=now))
        terminal_classes.append(c);hint_classes.append(hc)
    original=json.loads((ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{seed}/evaluation.json').read_text())
    original=next(r['depth_budget'] for r in original if r['n']==128)
    assert rows[4]['terminal']['exact_FS']==original['joint_graph_acc']
    assert rows[4]['terminal']['parent_exact']==original['node_acc']
    transition={name:[dict(to_loop=t,**matrix(cls[t-1],cls[t])) for t in range(1,13)] for name,cls in [('terminal',terminal_classes),('hint_aligned',hint_classes)]}
    # Same physical pointer/reach returning to its previous value after a change.
    aba=sum(int(((pp[t]==pp[t-2])&(pr[t]==pr[t-2])&((pp[t]!=pp[t-1])|(pr[t]!=pr[t-1]))).sum()) for t in range(2,13))
    late={}
    for name,cls in [('terminal',terminal_classes),('hint_aligned',hint_classes)]:
        late[name]=matrix(cls[4],cls[12])
    mismatch=pp[4]!=gt
    c1234=dict(mismatch=int(mismatch.sum()),semantic_mismatch=int((mismatch&(terminal_classes[4]==1)).sum()))
    stable=[]
    for t in range(12):stable.append(int(((pp[t:]==pp[t]).all(0)&(pr[t:]==pr[t]).all(0)).all(1).sum()))
    record=dict(group=g,seed=seed,curves=rows,transitions=transition,late_4_to_12=late,aba_node_events=aba,graphs_stable_through_12_by_loop=stable,mismatch_check=c1234)
    results.append(record)
    (OUT/f'{g}_{seed}.json').write_text(json.dumps(record,indent=2))
    print(g,seed,'t4',rows[4]['terminal'],'t12',rows[12]['terminal'],flush=True)

(OUT/'all_models.json').write_text(json.dumps(results,indent=2))
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
for mode in ['terminal','hint_aligned']:
 fig,axs=plt.subplots(3,3,figsize=(15,11),sharex=True,sharey=True)
 for ax,r in zip(axs.flat,results):
    for key in ['parent_exact','parent_valid','reach','joint','exact_FS','semantic_FS']:
        ax.plot(range(13),[x[mode][key] for x in r['curves']],label=key)
    ax.axvline(4,color='gray',ls=':');ax.set_title(f"{r['group']} / {r['seed']}");ax.set_ylim(-.03,1.03);ax.set_xlabel('Loop');ax.legend(fontsize=6)
 fig.suptitle(mode+' reference; t=4 formal budget, t=12 diagnostic');fig.tight_layout();fig.savefig(OUT/f'{mode}_convergence.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(12,11))
for ax,r in zip(axs.flat,results):
 m=np.array(r['late_4_to_12']['terminal']['counts']);ax.imshow(np.log1p(m),cmap='Blues')
 for i in range(3):
  for j in range(3):ax.text(j,i,str(m[i,j]),ha='center',va='center',color='red',fontsize=9)
 ax.set_xticks(range(3),['Invalid','Noncanonical','Exact'],rotation=25);ax.set_yticks(range(3),['Invalid','Noncanonical','Exact']);ax.set_title(f"{r['group']} / {r['seed']}")
fig.suptitle('Loop 4 -> 12 node state counts; rows=before, columns=after');fig.tight_layout();fig.savefig(OUT/'late_transition_matrices.png',dpi=160);plt.close(fig)
lines=['# Semantic BFS：九个模型逐轮结果','', '固定n128的1024图；所有百分数均以同一终态为参照。t<算法完成时可能不满足终态，不视作中间算法错误；对应hint的曲线/转移另存hint_aligned。','', '|组|seed|loop|Canonical Parent %|Valid Parent %|Invalid Parent %|Reach %|Joint %|Exact FS %|Semantic FS %|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in results:
 for x in r['curves']:
    a=x['terminal'];vals=[a[k]*100 for k in ['parent_exact','parent_valid','invalid_parent','reach','joint','exact_FS','semantic_FS']]
    lines.append(f"|{r['group']}|{r['seed']}|{x['loop']}|"+'|'.join(f'{v:.4f}' for v in vals)+'|')
(OUT/'LOOP_TABLE.md').write_text('\n'.join(lines),encoding='utf8')
print('PASS: explicit chains; exact FS and parent regression; transition partitions; separate hint and terminal references')
