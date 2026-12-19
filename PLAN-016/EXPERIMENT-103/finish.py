"""Complete any missing arm on the same sample in 32 independent blocks.
If batched CPU kernels do not give bitwise-identical controls, re-evaluate
the whole site as three independent forwards and keep the strict check.
"""
from audit import *
from dataclasses import fields
import multiprocessing as mp


class Separate:
    def __init__(self,m,ex):
        self.m=m
        self.x=collate([ex]).inputs

    def parameters(self):
        return self.m.parameters()

    def __call__(self,x,T,hook):
        paths=[]
        for i in range(3):
            def single(t,*states):
                new=hook(t,*(torch.cat([v]*3) for v in states))
                return None if new is None else tuple(z[i:i+1] for z in new)
            paths.append(self.m(self.x,T,single))
        def cat(seq):
            if isinstance(seq[0],tuple):
                return tuple(cat(v) for v in zip(*seq))
            return torch.cat(seq)
        return [type(triple[0])(*(cat([getattr(v,f.name) for v in triple]) for f in fields(triple[0])))
                for triple in zip(*paths)]


def block(k):
    sums={}
    cases=[]
    for i,e in enumerate(events[k*8:k*8+8]):
        try:
            item=one(m,e,sums,debug=(i==0))
        except AssertionError as err:
            import traceback
            where=traceback.extract_tb(err.__traceback__)[-1].line
            if 'torch.equal(vals' not in where:
                raise
            print('control mismatch',e[1].seed,k,i,flush=True)
            item=one(Separate(m,e[1]),e,sums,debug=True)
            item['separate']=True
        cases.append(item)
    assert ver==[p._version for p in m.parameters()] and all(p.grad is None for p in m.parameters())
    print('block',k,flush=True)
    return cases,subtotal(sums)


def init(seed,arm):
    global m,events,ver

    events=list(design())
    m,dig=load(seed,arm)
    ver=[p._version for p in m.parameters()]

if __name__=="__main__":
    seed,arm=int(sys.argv[1]),sys.argv[2]
    with mp.get_context('fork').Pool(12,initializer=init,initargs=(seed,arm)) as pool:
        result=pool.map(block,range(32),chunksize=1)
    _,dig=load(seed,arm)
    cases=sum([r[0] for r in result],[])
    batches=[r[1] for r in result]
    with (DEST/f"{seed}-{arm}.json").open("x") as f:
        json.dump(dict(seed=seed,arm=arm,sha=dig,cases=cases,batches=batches),f,allow_nan=False)
    print("done",seed,arm,len(cases),flush=True)
