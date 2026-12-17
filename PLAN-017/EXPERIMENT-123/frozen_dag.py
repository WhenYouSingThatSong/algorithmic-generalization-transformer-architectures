"""Frozen DAG consumption audit. Run from the repository root in a fresh tmp/ subdirectory."""
import contextlib, csv, gzip, hashlib, io, json, os, subprocess, sys, time
from pathlib import Path
import delayed_use as du
import equal_values as eq
from runtime import Runtime, setup, P

HERE = Path(__file__).resolve().parent
BASE = Path('PLAN-004/EXPERIMENT-032/results/c-basic-evaluation-audit.json')
B = 12


def corpus():
    cases = {}
    for label, mod, f in [('base', du, 'structure.csv'), ('equal', eq, 'equal_values.csv')]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mod.audit()
        assert out.getvalue().splitlines() == (HERE/f).read_text().splitlines()
        for d in du.DEPTHS:
            rows = []
            for i in range(du.COUNT):
                triple = du.family(d, i) if label == 'base' else eq.matched(d, i)[0]
                assert sorted(triple) == [0, d//2, d-1]
                for w in sorted(triple):
                    rows.append((i, w, triple[w]))
            cases[label, d+2] = rows
    return cases


def batch(rt, rows, T):
    import torch
    # Complete triples with identical token layout. No teacher values in inputs.
    x = torch.tensor([rt.tok.encode_tokens(g['tokens']) for _,_,g in rows], device=rt.device)
    idx = [n['pos'] for n in rows[0][-1]['nodes']]
    assert len(idx)==128 and x.shape==(B,755,6) and torch.all(x[:,idx,3]>=23)
    assert all(idx==[n['pos'] for n in g['nodes']] for _,_,g in rows)
    loc = idx[-2]
    h = rt.init(x)
    obs, flags = [], []
    saved = torch.zeros_like(h[:,loc])
    times = torch.tensor([T-1-w for _,w,_ in rows], device=x.device)
    for t in range(1,T):
        h, ls, _ = rt.forward(h)
        saved[times==t] = h[times==t,loc]
        obs.append(torch.stack([ls[3][:,idx].argmax(-1),ls[1][:,idx].argmax(-1)],-1))
        flags.extend((h.isfinite().all(),ls[3].isfinite().all(),ls[1].isfinite().all()))
    def final(state):
        y, logits, _ = rt.forward(state)
        flags.extend((y.isfinite().all(),logits[3].isfinite().all(),logits[1].isfinite().all()))
        return torch.stack([logits[3][:,idx].argmax(-1),logits[1][:,idx].argmax(-1)],-1)
    clean = final(h)
    obs.append(clean)
    order = torch.arange(B,device=x.device).reshape(-1,3)
    variants = {}
    for name, states in [('self',h[:,loc]),('early',saved),
                         ('next',h[order.roll(-1,1).flatten(),loc]),
                         ('prev',h[order.roll(1,1).flatten(),loc])]:
        alt = h.clone()
        alt[:,loc] = states
        out = final(alt)
        if name=='self':
            assert torch.equal(out,clean)
        variants[name]=out[:,-1,0].tolist()
    assert torch.stack(flags).all().item()
    trace=torch.stack(obs,1).cpu().numpy()
    ids=x[:,idx,1].tolist()
    assert all(len(set(v))==128 for v in ids)
    for j,(gid,wait,g) in enumerate(rows):
        yield dict(gid=gid,wait=wait,ids=ids[j],truth=[v['truth'] for v in g['nodes']],
                   parents=[v['parents'] for v in g['nodes']],depth=[v['depth'] for v in g['nodes']],
                   value=trace[j,:,:,0].tolist(),variable=trace[j,:,:,1].tolist(),
                   patch={k:v[j] for k,v in variants.items()})


def main():
    assert __debug__ and B%3==0
    start=time.time()
    dest=HERE/'output'
    dest.mkdir()
    models=json.loads(BASE.read_text())['models']
    assert [a['arm'] for a in models]==['initial','hold','noise','semantic']
    for m in models:
        assert P.sha(m['path'])==m['sha256']
    cases=corpus()
    print('input hashes and checkpoint hashes verified',flush=True)
    setup()
    import torch
    torch.manual_seed(2026)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6' and torch.cuda.device_count()==1
    meta=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              models={m['arm']:m['sha256'] for m in models},gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,cuda=torch.version.cuda,batch=B,seed=2026,
              files={p.name:P.sha(p) for p in list(HERE.glob('*.py'))+list(HERE.glob('*.csv'))},
              config=P.CONFIG,precision='medium',traces={})
    with torch.inference_mode():
        for model in models:
            arm=model['arm']
            rt=Runtime(dict(model,family='C',config=P.CONFIG))
            assert rt.continuous and not rt.model.training
            path=dest/(arm+'.jsonl.gz')
            with gzip.open(path,'xt',compresslevel=2) as file:
                for (label,T),rows in cases.items():
                    for j in range(0,len(rows),B):
                        for row in batch(rt,rows[j:j+B],T):
                            file.write(json.dumps(dict(row,arm=arm,version=label,T=T),separators=(',',':'))+'\n')
                    print(arm,label,T,len(rows),round(time.time()-start,1),flush=True)
            meta['traces'][arm]=P.sha(path)
            del rt
    meta['seconds']=time.time()-start
    (dest/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('DONE',meta['seconds'])


if __name__=='__main__':
    main()
