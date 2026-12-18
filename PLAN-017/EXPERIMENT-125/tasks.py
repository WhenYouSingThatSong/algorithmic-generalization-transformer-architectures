"""Controlled, online tasks. No dependency on either author's pipeline."""
import hashlib, json, random
from collections import Counter

def register(r,L,w,k,quiet=False):
    assert 0<=k<=L-2-w
    init=r.sample(range(100),4)
    a,b,c,d=r.sample(range(4),4)
    def orient(x,y):
        return (x,y) if r.randrange(2) else (y,x)
    moves=set(r.sample(range(L-w-2),k))
    # Go backwards from the two sources at the fork. A selected swap moves both.
    prefix=[orient(a,b) if j in moves else orient(c,d) for j in range(L-w-2)]
    tail=[tuple(r.sample([b,c,d],2)) for _ in range(w)]
    last=orient(a,d)
    rev=r.randrange(2)
    rows=[]
    for update in (False,True):
        fork=(a if update else c,b)
        if rev: fork=fork[::-1]
        vals=init[:] + [-1]
        depth=[0]*5
        steps=[]
        history=[]
        def copy(i,j):
            steps.append((i,j))
            vals[j]=vals[i]
            depth[j]=depth[i]+1
            history.append(vals[:4])
        for j,(i,h) in enumerate(prefix+[fork]+tail+[last]):
            if j==len(prefix):
                old,new=vals[a],vals[b]
            expect=vals[:4]
            if quiet and len(prefix)<j<L-1:
                for src in (i,h,i): copy(src,4)
            else:
                expect[i],expect[h]=expect[h],expect[i]
                copy(i,4);copy(h,i);copy(4,h)
            assert vals[:4]==expect
        assert vals[d]==(new if update else old)
        # Independent reverse lookup through the actual copies.
        position=d; chain=0
        for src,dst in reversed(steps):
            if dst==position: position=src; chain+=1
        assert init[position]==vals[d] and chain==depth[d]
        rows.append(dict(init=init,x=steps,y=vals[:4],a=a,d=d,old=old,new=new,chain=chain,
                         cut=3*(len(prefix)+1),k=k,w=w,history=history))
    return rows

# symbols w0,w1,i0,i1,r = 0..4
def bit(r,L,w,style='flip'):
    age=8 if style=='older' else 0
    reset=style=='reset'
    j=L-2-w-2*reset
    m=j-1-age
    assert m>=0
    b=lambda:r.randrange(2)
    prefix=[b() if t==0 else r.choices([b(),2+b(),4],[1,8,1])[0] for t in range(m)]
    old=b(); new=old if style=='same' else 1-old
    prefix+=[old]+[2+b() for _ in range(age)]
    suffix=[2+(old if style=='agree' else 1-old if style=='oppose' else b()) for _ in range(w)]+[4]
    if reset: suffix+=[b(),4]
    rows=[]
    for update in (False,True):
        x=prefix+[new if update else 2+new]+suffix
        mem=None; y=[]
        for v in x:
            if v<2: mem=v
            y.append(mem if v==4 else -100)
        pos=j+1+w
        assert x[0]<2 and len(x)==L and x[-1]==4 and y[pos]==(new if update else old)
        for t,h in enumerate(x):
            if h==4: assert y[t]==next(i for i in reversed(x[:t]) if i<2)
        rows.append(dict(x=x,init=[0],y=y,cut=j+1,pos=pos,old=old,new=new,w=w))
    return rows


def cells(task):
    if task=='reg':
        for L in (8,16,32):
            for w in (0,2,6,14,30):
                if w<=L-2: yield L,w,0,'normal'
        for k in (2,6): yield 16,2,k,'normal'
        yield 16,6,0,'quiet'
    else:
        for L in (32,64,128):
            for w in (0,4,12,28,60):
                if w<=L-3: yield L,w,0,'flip'
        for style in ('same','older','agree','oppose','reset'):
            yield 64,12,0,style


class Data:
    def __init__(self,task):
        self.task=task
        self.seen=set()
        self.checks={}
        self.rejects=Counter()
    def group(self,split,n,L,w=None,k=None,style=None):
        label=f'{split}-{L}-{w}-{k}-{style}'
        r=random.Random('p017-125-a/'+self.task+'/'+label)
        digest=hashlib.sha256()
        def key(row):
            return hashlib.sha256(json.dumps([row['init'],row['x']]).encode()).digest()
        rows=[]
        for attempt in range(100*n):
            quiet=style=='quiet'
            if self.task=='reg':
                W=r.randrange(L-1) if w is None else w
                K=r.randrange(L-1-W) if k is None else k
                if quiet:
                    # Replay retained base inputs, only replace the waiting instructions.
                    x=self.ref[len(rows)//2]
                    g=random.Random();g.setstate(x)
                    pair=register(g,L,W,K,True)
                else:
                    state=r.getstate()
                    pair=register(r,L,W,K)
            else:
                W=r.randrange(L-2) if w is None else w
                pair=bit(r,L,W,style or ('same' if r.random()<.1 else 'flip'))
            keys=list(map(key,pair))
            assert keys[0]!=keys[1]
            if any(h in self.seen for h in keys):
                self.rejects[label]+=1
                assert not quiet
                continue
            if self.task=='reg' and split=='test' and (L,w,k,style)==(16,6,0,'normal'):
                if not rows: self.ref=[]
                self.ref.append(state)
            cut=pair[0]['cut']
            assert cut==pair[1]['cut'] and pair[0]['x'][cut:]==pair[1]['x'][cut:]
            if self.task=='reg': assert pair[0]['x'][:cut-3]==pair[1]['x'][:cut-3]
            else: assert pair[0]['x'][:cut-1]==pair[1]['x'][:cut-1]
            self.seen.update(keys)
            for h in keys: digest.update(h)
            rows.extend(pair)
            if len(rows)==2*n: break
        assert len(rows)==2*n
        self.checks[label]=digest.hexdigest()
        return rows
