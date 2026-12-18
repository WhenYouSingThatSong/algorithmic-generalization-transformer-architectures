"""Clean end-of-budget scores. No test-time interventions or extra solve rounds."""
import sys, json, gzip, time, os, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parent/'plan017-exp123-v1'
sys.path.insert(0,str(old))
import delayed_use as du, equal_values as eq
from runtime import Runtime, setup, P
from train_pair import arms,seeds,source


def corpus():
    prev=json.loads((old/'output/run.json').read_text())
    for name in ('delayed_use.py','equal_values.py'):
        assert P.sha(old/name)==prev['files'][name]
    rows={}; seen=set(); hashes={}
    for split in ('seen','new'):
        for version in ('base','equal'):
            for depth in du.DEPTHS:
                T=depth+2
                ids=range(64) if split=='seen' else range(124000,124000+(16 if T<34 else 32))
                h=hashlib.sha256()
                block=[]
                for gid in ids:
                    gs=du.family(depth,gid) if version=='base' else eq.matched(depth,gid)[0]
                    assert sorted(gs)==[0,depth//2,depth-1]
                    for w,g in sorted(gs.items()):
                        du.verify(g,depth,w)
                        if version=='equal':
                            assert [r['truth'] for r in g['nodes']]==[r['truth'] for r in gs[0]['nodes']]
                        assert sum(a!=b for a,b in zip(g['tokens'],gs[0]['tokens'],strict=True))==int(w>0)
                        data=json.dumps(g['tokens'],separators=(',',':')).encode()
                        assert data not in seen
                        seen.add(data); h.update(data)
                        block.append((gid,w,g))
                hashes[f'{split}/{version}/{T}']=h.hexdigest()
                rows[split,version,T]=block
    assert len(seen)==2112
    return rows,hashes


def facts(y,parents,w,v):
    u,z=126,127
    other,=[k for k in parents[z] if k!=u]
    use=v[-2][u]==y[u]
    start=len(v)-2-w
    seq=[row[u]==y[u] for row in v[start:-1]]
    assert len(seq)==1+w
    return dict(start=seq[0],use=use,lost=seq[0] and not use,late=use and not seq[0],
                missing=v[start][u]>=23,ever=any(seq),any_lost=any(seq) and not use,
                stable=all(seq),long=v[-2][other]==y[other],z=v[-1][z]==y[z],
                full=v[-1]==y)


def old_trace(arm,corpus):
    meta=json.loads((old/'output/run.json').read_text())
    file=old/'output'/(arm+'.jsonl.gz')
    assert P.sha(file)==meta['traces'][arm]
    if arm=='initial':
        assert meta['models'][arm]==seeds[2026]
    else:
        assert meta['models'][arm]==P.sha(Path('tmp/analysis/c-corruption-pilot-20261115')/arm/'final.ckpt')
    with gzip.open(file,'rt') as f:
        for line in f:
            r=json.loads(line); T=r['T']; w=r['wait']; gid=r['gid']; ver=r['version']
            g=corpus['seen',ver,T][gid*3+[0,T//2-1,T-3].index(w)][2]
            assert r['truth']==[v['truth'] for v in g['nodes']]
            assert r['parents']==[v['parents'] for v in g['nodes']]
            yield dict(split='seen',version=ver,T=T,gid=gid,w=w,**facts(r['truth'],r['parents'],w,r['value']))


def batch(rt,rows,T):
    import torch
    x=torch.tensor([rt.tok.encode_tokens(g['tokens']) for _,_,g in rows],device=rt.device)
    idx=[v['pos'] for v in rows[0][2]['nodes']]
    assert len(rows)==12 and x.shape==(12,755,6) and torch.all(x[:,idx,3]>=23)
    assert all(len(set(v))==128 for v in x[:,idx,1].tolist())
    h=rt.init(x)
    trace=[];flags=[]
    for _ in range(T):
        h,ls,_=rt.forward(h)
        trace.append(ls[3][:,idx].argmax(-1))
        flags.extend([h.isfinite().all(),ls[3].isfinite().all()])
    assert torch.stack(flags).all()
    v=torch.stack(trace,1)
    prefix=v[:,:,:126].reshape(4,3,T,126)
    assert torch.all(prefix==prefix[:,:1])
    return v.tolist()


def main(seed,arm):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='6'
    setup()
    import torch
    assert torch.cuda.device_count()==1
    torch.manual_seed(2026)
    out=here/f'eval-{seed}-{arm}'
    out.mkdir()
    start=time.time()
    rows,hashes=corpus()
    if arm=='initial':
        path=source(seed); h=seeds[seed]; replay=seed==2026
    else:
        folder=here/f'{seed}-{arm}'
        spec=json.loads((folder/'pair.json').read_text())
        assert spec['source_sha']==seeds[seed] and spec['arm']==arm
        path=folder/'final.ckpt'; h=spec['checkpoint']; replay=spec['exact_historical'] is True
    rt=Runtime(dict(path=str(path),family='C',config=P.CONFIG,arm=arm,sha256=h))
    assert rt.continuous and not rt.model.training
    trace=out/'trace.gz'
    cases=[]
    if replay:
        cases.extend(old_trace(arm,rows))
        assert len(cases)==1536
    with torch.inference_mode(),gzip.open(trace,'xt') as f:
        for (split,version,T),block in rows.items():
            if split=='seen' and (seed!=2026 or replay): continue
            for j in range(0,len(block),12):
                group=block[j:j+12]
                for (gid,w,g),v in zip(group,batch(rt,group,T),strict=True):
                    key=dict(split=split,version=version,T=T,gid=gid,w=w)
                    y=[r['truth'] for r in g['nodes']]
                    parents=[r['parents'] for r in g['nodes']]
                    cases.append(dict(**key,**facts(y,parents,w,v)))
                    f.write(json.dumps(dict(**key,value=v),separators=(',',':'))+'\n')
            print(seed,arm,split,version,T,round(time.time()-start,1))
    assert len(cases)==(2112 if seed==2026 else 576)
    fn=out/'cases.json'
    fn.write_text(json.dumps(cases,separators=(',',':')))
    meta=dict(seed=seed,arm=arm,ckpt=h,hashes=hashes,old_reused=replay,trace=P.sha(trace),
              rounds=rt.calls,seconds=time.time()-start,cases=P.sha(fn),code=P.sha(Path(__file__)))
    (out/'done.json').write_text(json.dumps(meta))
    print('EVAL PASS',seed,arm,rt.calls)


if __name__=='__main__': main(int(sys.argv[1]),sys.argv[2])
