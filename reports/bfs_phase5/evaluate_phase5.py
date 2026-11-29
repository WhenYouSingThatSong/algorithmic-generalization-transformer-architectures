"""Frozen checkpoint inference; independent queue BFS; never edits production inputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='1'
os.environ['JAX_PLATFORMS']='cpu'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,hashlib,inspect
from pathlib import Path
from collections import deque
import numpy as np
import torch
ROOT=Path('/nfs-data/sdd/cuiyuehan/loop_self_correction/new')
OUT=ROOT/'reports/bfs_phase5'
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT)]
from clrs_bfs_aligned import Model,batch
from clrs_bfs_v2 import counts,row
import clrs._src.algorithms.graphs as graphs
import clrs._src.samplers as samplers

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8*1024*1024),b''): h.update(x)
    return h.hexdigest()

def distances(adj,s):
    # Graph convention: adj[u,v] denotes u -> v; no predicted states used.
    ans=np.full(s.shape,-1,dtype=np.int64)
    for g in range(len(s)):
        src=int(s[g].argmax());ans[g,src]=0;q=deque([src])
        while q:
            u=q.popleft()
            for v in np.flatnonzero(adj[g,u]):
                if ans[g,v]<0: ans[g,v]=ans[g,u]+1;q.append(int(v))
    return ans

def validity(p,adj,d):
    G,N=p.shape;gi=np.arange(G)[:,None];vi=np.arange(N)[None,:]
    bounds=(p>=0)&(p<N);safe=p.clip(0,N-1)
    edge=adj[gi,safe,vi];pd=d[gi,safe]
    local=bounds&edge&(pd>=0)&(pd+1==d)
    return np.where(d>0,local,bounds&(p==vi))

def metric(p,r,adj,d,gt,truth):
    valid=validity(p,adj,d);sr=r==(d>=0);ep=p==gt;er=r==truth
    G,N=p.shape;reachable=d>0;source=d==0;unreach=d<0
    pct=lambda v:float(v.mean()*100)
    masked=lambda v,m:float(v[m].mean()*100) if m.any() else None
    # Explicit whole-chain diagnostic, separate from local semantic definition.
    cur=p.clip(0,N-1);gi=np.arange(G)[:,None];hit=d[gi,cur]==0
    for _ in range(N):
        cur=p[gi,cur].clip(0,N-1);hit|=d[gi,cur]==0
    chain=valid&np.where(reachable,hit,True)
    solved=(valid&sr).all(1)
    assert np.array_equal(solved,(chain&sr).all(1))
    return dict(exact_parent=pct(ep),exact_reach=pct(er),exact_joint_node=pct(ep&er),exact_fs=pct((ep&er).all(1)),
        semantic_parent=masked(valid,reachable),reachable_non_source_parent_validity=masked(valid,reachable),
        source_convention_accuracy=masked(valid,source),unreachable_parent_convention_accuracy=masked(valid,unreach),
        valid_parent_all_nodes=pct(valid),semantic_reach=pct(sr),semantic_joint_node=pct(valid&sr),semantic_fs=pct(solved),
        chain_valid_joint_node=pct(chain&sr),reachable_non_source_count=int(reachable.sum()),source_count=int(source.sum()),unreachable_count=int(unreach.sum()),
        parent_mismatch_count=int((~ep).sum()),legal_alternative_mismatch_count=int((~ep&valid&reachable).sum()),invalid_parent_count=int((~valid).sum())),valid&sr,chain&sr

def self_test():
    a=np.zeros((1,5,5),bool);a[0,0,[1,2]]=True;a[0,1,3]=True;a[0,2,3]=True
    s=np.array([[1,0,0,0,0]]);d=distances(a,s)
    assert d.tolist()==[[0,1,1,2,-1]]
    p=np.array([[0,0,0,2,4]]);assert validity(p,a,d).all()
    for idx,value in [(0,1),(3,0),(3,4),(3,8),(4,0),(1,3)]:
        bad=p.copy();bad[0,idx]=value;assert not validity(bad,a,d)[0,idx]
    rev=distances(a,np.array([[0,0,0,1,0]]));assert rev.tolist()==[[-1,-1,-1,0,-1]]
    print('PASS directed BFS, alternative, distance, source, unreachable, range, reverse edge',flush=True)

@torch.no_grad()
def main():
    self_test();OUT.mkdir(exist_ok=True)
    raw=OUT/'raw';raw.mkdir(exist_ok=False)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('medium')
    torch.cuda.set_per_process_memory_fraction(.08)
    manifest={'datasets':{},'models':{},'sources':{},'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'batch_size':16,'matmul_precision':'medium'}
    for path in [ROOT/'experiments/clrs_bfs_aligned.py',ROOT/'experiments/clrs_bfs_v2.py',ROOT/'experiments/clrs_bfs_scale.py']:
        manifest['sources'][str(path)]=sha(path)
    (OUT/'CLRS_SOURCE.txt').write_text(inspect.getsource(graphs.bfs)+'\n'+inspect.getsource(samplers.BfsSampler))
    datasets={}
    for n in [32,64,128]:
        path=ROOT/f'runs/bfs_paper_aligned_data/test_n{n}.pt';saved=torch.load(path,weights_only=True)
        assert saved['meta']==dict(n=n,count=1024,seed=910003)
        b=saved['data'];a=b['adj'].numpy()>0;s=b['s'].numpy();d=distances(a,s)
        gt=b['out'].numpy();truth=b['final_reach'].numpy()>.5
        assert np.all(s.sum(1)==1) and np.array_equal(d>=0,truth)
        assert validity(gt,a,d).all()
        datasets[n]=(b,a,d,gt,truth)
        manifest['datasets'][n]=dict(path=str(path),sha256=sha(path),meta=saved['meta'],symmetric=bool(np.array_equal(a,a.transpose(0,2,1))),source_self=bool((gt[d==0]==np.broadcast_to(np.arange(n),gt.shape)[d==0]).all()),unreachable_nodes=int((d<0).sum()),historical_depth_loops=max(1,int(b['lengths'].max())-1)+1)
    allrows=[];regression=[];transitions=[]
    for g in 'ABC':
      for seed in [42,1234,2025]:
        run=ROOT/f'runs/bfs_paper_aligned_v1/{g}_seed{seed}';path=run/'last.pt'
        ck=torch.load(path,map_location='cpu',weights_only=False);config=json.loads((run/'config.json').read_text())
        assert ck['config']==config and ck['epoch']==100 and config['group']==g and config['seed']==seed
        m=Model(g);assert m.architecture==config['architecture'];m.load_state_dict(ck['model'],strict=True);m.eval().cuda()
        manifest['models'][f'{g}_{seed}']=dict(path=str(path),sha256=sha(path),epoch=ck['epoch'],global_step=ck['global_step'],config=config)
        original=json.loads((run/'evaluation.json').read_text())
        for n,(data,a,d,gt,truth) in datasets.items():
            pp=[];rr=[];totals={t:[0]*6 for t in range(1,13)}
            for start in range(0,1024,16):
                b=batch(data,torch.arange(start,start+16),torch.device('cuda'));st=m.initial(b);ps=[];rs=[]
                for t in range(1,13):
                    pl,rl,st=m.step(b,st);ps.append(pl.argmax(-1).cpu().numpy());rs.append((rl>0).cpu().numpy())
                    totals[t]=[x+y for x,y in zip(totals[t],counts(pl,rl,b))]
                pp.append(np.stack(ps));rr.append(np.stack(rs))
            p=np.concatenate(pp,1);r=np.concatenate(rr,1)
            np.savez_compressed(raw/f'{g}_{seed}_n{n}.npz',parent=p,reach=r)
            hist=next(x for x in original if x['n']==n)
            for t in range(1,13):
                old=next(x for x in hist['curve'] if x['loops']==t);new=row(totals[t])
                dif={k:[old[k],new[k]] for k in new if old[k]!=new[k]}
                regression.append(dict(group=g,seed=seed,n=n,loops=t,pass_exact=not dif,differences=dif))
                if dif:
                    (OUT/'REGRESSION_FAILURE.json').write_text(json.dumps(regression,indent=2))
                    raise RuntimeError(f'Exact mismatch {g} {seed} n{n} t{t}: {dif}; aggregation stopped')
            if n==128:
                z=np.load(ROOT/f'reports/bfs_analysis_abc/deep_v3/{g}_{seed}_trajectories.npz')
                assert np.array_equal(p,z['parent'][1:]) and np.array_equal(r,z['reach'][1:]),'deep_v3 decoded mismatch'
            states={};chains={}
            for t in [4,12]:
                vals,states[t],chains[t]=metric(p[t-1],r[t-1],a,d,gt,truth)
                allrows.append(dict(model=g,seed=seed,scale=n,loops=t,**vals))
            for name,z in [('local_semantic',states),('chain_semantic_phase3',chains)]:
                old,new=z[4],z[12]
                transitions.append(dict(model=g,seed=seed,scale=n,definition=name,invalid_to_valid=int((~old&new).sum()),valid_to_invalid=int((old&~new).sum()),invalid_to_invalid=int((~old&~new).sum()),valid_to_valid=int((old&new).sum())))
            print('PASS',g,seed,n,'exact loops1..12 and deep_v3',flush=True)
        del m,ck;torch.cuda.empty_cache()
        (OUT/'progress.json').write_text(json.dumps(allrows,indent=2))
    (OUT/'results.json').write_text(json.dumps(allrows,indent=2));(OUT/'transitions.json').write_text(json.dumps(transitions,indent=2));(OUT/'regression.json').write_text(json.dumps(regression,indent=2));(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    # Frozen inputs are hashed again after inference.
    for v in list(manifest['models'].values())+list(manifest['datasets'].values()): assert sha(v['path'])==v['sha256']
    print('COMPLETE: 54 result rows, 324 exact regressions; frozen hashes unchanged',flush=True)

if __name__=='__main__':main()
