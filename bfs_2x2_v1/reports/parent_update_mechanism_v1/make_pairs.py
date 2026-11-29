import csv,hashlib,json,io,zipfile
from collections import deque,Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def bfs(a,s):
    n=len(a);d=np.full(n,-1,np.int16);p=np.arange(n,dtype=np.int16);d[s]=0;q=deque([s])
    while q:
        u=q.popleft()
        for v in np.flatnonzero(a[u]):
            if d[v]<0:d[v]=d[u]+1;p[v]=u;q.append(int(v))
    return d,p
def fingerprint(a,s):return hashlib.sha256(np.packbits(a).tobytes()+int(s).to_bytes(4,'little')).hexdigest()
def main():
    (ROOT/'data').mkdir(exist_ok=True);used=set();manifest=[];audits=[]
    old=ROOT.parent/'state_transition_v1/source_snapshot.zip'
    with zipfile.ZipFile(old) as z:
        for n in [32,64,128]:
            a=np.load(io.BytesIO(z.read(f'datasets/n{n}.npz')))
            used.update(fingerprint(g>.5,s.argmax()) for g,s in zip(a['adj'],a['s']))
        m=json.loads(z.read('reports/bfs_steering_v1/STEERING_SPLIT_MANIFEST.json'))
        used.update(x['graph_sha256'] for k in ['fit','selection','evaluation'] for x in m[k])
    with (ROOT.parent/'error_mechanism_v1/STATE_PAIRS_MANIFEST.csv').open() as f:
        for row in csv.DictReader(f):
            used.update(row[k] for k in ['graph_sha256','counterfactual_sha256','placebo_sha256'])
    for n in [32,128]:
        for si,(split,count) in enumerate([('fit',64),('pilot',32),('evaluation',32)]):
            seed=28000000+n*100+si;rng=np.random.default_rng(seed);graphs=[];records=[];reject=Counter();attempts=0
            while len(graphs)<count:
                attempts+=1
                a=np.triu(rng.random((n,n))<.25,1);a=a|a.T;np.fill_diagonal(a,True);s=int(rng.integers(n));h=fingerprint(a,s)
                if h in used:reject['duplicate']+=1;continue
                d,p=bfs(a,s);candidates=[]
                for t in np.flatnonzero(d>=2):
                    valid=np.flatnonzero(a[:,t]&(d==d[t]-1)&(np.arange(n)!=p[t]))
                    wrong=np.flatnonzero(a[:,t]&(d==d[t])&(np.arange(n)!=t))
                    nonedge=np.flatnonzero(~a[:,t]&(d==d[t]-1))
                    if len(valid) and len(wrong) and len(nonedge):candidates.append((t,valid,wrong,nonedge))
                if not candidates:reject['no_matched_target']+=1;continue
                t,valid,wrong,nonedge=candidates[int(rng.integers(len(candidates)))];alt=int(rng.choice(valid));inv=int(rng.choice(wrong));inv2=int(rng.choice(nonedge))
                cf=a.copy();cf[alt,t]=cf[t,alt]=False
                if not np.array_equal(bfs(cf,s)[0],d):reject['counterfactual_changes_distances']+=1;continue
                placebo_candidates=rng.permutation(np.flatnonzero(a[:,t]&(np.arange(n)!=t)&(d!=d[t]-1)));placebo=None;removed=-1
                for u in placebo_candidates:
                    candidate=a.copy();candidate[u,t]=candidate[t,u]=False
                    if np.array_equal(bfs(candidate,s)[0],d):placebo=candidate;removed=int(u);break
                if placebo is None:reject['no_distance_preserving_placebo']+=1;continue
                cfhash=fingerprint(cf,s);phash=fingerprint(placebo,s)
                if cfhash in used or phash in used:reject['counterfactual_duplicate']+=1;continue
                idx=len(graphs);used.update([h,cfhash,phash]);graphs.append((a,cf,placebo,s,d,p))
                rec=dict(n=n,split=split,graph_id=f'n{n}_{split}_{idx:04}',index=idx,generation_seed=seed,attempt=attempts,graph_sha256=h,counterfactual_sha256=cfhash,placebo_sha256=phash,source=s,target=int(t),canonical=int(p[t]),alternative=alt,invalid_distance=inv,invalid_nonedge=inv2,placebo_removed_node=removed,depth=int(d[t]),target_degree=int(a[t].sum()),canonical_degree=int(a[p[t]].sum()),alternative_degree=int(a[alt].sum()),invalid_degree=int(a[inv].sum()),parent_confidence=.9,reach=1,random_node=int(rng.choice(np.flatnonzero(np.arange(n)!=t))))
                records.append(rec);manifest.append(rec)
            ar=dict(adj=np.stack([g[0] for g in graphs]),counterfactual=np.stack([g[1] for g in graphs]),placebo=np.stack([g[2] for g in graphs]),source=np.array([g[3] for g in graphs]),distance=np.stack([g[4] for g in graphs]),canonical=np.stack([g[5] for g in graphs]))
            for k in ['target','alternative','invalid_distance','invalid_nonedge','random_node']:ar[k]=np.array([r[k] for r in records])
            np.savez_compressed(ROOT/'data'/f'n{n}_{split}.npz',**ar)
            audits.append(dict(n=n,split=split,graphs=count,attempts=attempts,rejections=dict(reject),seed=seed))
    with (ROOT/'STATE_PAIRS_MANIFEST.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    (ROOT/'DATA_AUDIT.json').write_text(json.dumps(audits,indent=2))
    lines=['# Counterfactual data audit','', 'Generated independent undirected ER(.25) graphs with self-adjacency. This matches the observed test graph family; it is not a claimed reproduction of the CLRS RNG stream. All original evaluation, old-pilot development and Phase7 graph-family hashes are excluded. New graph families and graph counterfactuals are disjoint across splits.','', '|n|split|accepted|attempted|rejections|','|---|---|---:|---:|---|']
    for a in audits:lines.append(f"|{a['n']}|{a['split']}|{a['graphs']}|{a['attempts']}|{a['rejections']}|")
    lines += ['', 'Principal parent conditions share the same graph, source, target, reach=1, hidden, other nodes and .9-confidence probability spectrum. Pairwise replacement between distinct parent IDs has exactly equal row L2 norm; distance to the original natural soft state need not match and is measured as a nuisance feature. Alternative IDs are sampled, not lowest-index selected.',
        'Canonical and alternative are shortest-path-valid; wrong-distance parents are nonself graph neighbors at the target depth; nonedge parents have the correct predecessor depth but no edge. All conditions retain the same target depth/degree within graph.',
        'Graph counterfactual removes alternative↔target while another valid parent remains; every BFS distance is unchanged. The Parent ID and feedback fields are identical across original and counterfactual. Placebo removes a different target edge while retaining alternative-parent validity and all distances. Each changes two adjacency cells, but donor-node degree and edge location differ: graph edits remain a confound.',
        'Identifiability limit: Parent ID+full graph+source mathematically determine validity. No experiment can hold all these fixed while changing true validity. Structural-oracle baseline must score perfectly; incremental hidden signal is relative to limited baselines, not independent information in the information-theoretic sense.',
        'Fixed confidence/diagonal/reach fields cannot classify the principal four parent conditions. Edge presence alone detects nonedge invalids but cannot distinguish wrong-distance neighbors. Phase8 does not use a pending condition.']
    (ROOT/'COUNTERFACTUAL_DATA_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('PAIRS_COMPLETE',json.dumps(audits),flush=True)
if __name__=='__main__':main()
