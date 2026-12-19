"""Independent denominators, trajectory accounting and serialized array identity."""
from measure import *
def auditbank():
    h=hashlib.sha256()
    for f in sorted((ROOT/'bank').glob('*.npz')):
        h.update(f.stem.encode())
        with np.load(f) as z:
            for k in sorted(z.files):
                a=z[k];h.update((k+str(a.shape)+str(a.dtype)).encode());h.update(a.tobytes())
    print('arrays',h.hexdigest())
    return h.hexdigest()
def check(key):
    files=sorted((ROOT/'traces'/key).glob('*.npz'));assert len(files)==21
    with (ROOT/'account'/(key+'.csv')).open() as f:rows={(r['split'],r['gid']):r for r in csv.DictReader(f)}
    done=[];cnt=0
    for f in files:
        with np.load(f) as z:
            for gid,s,h,b,v,Y,gap,ext in refs(f.stem):
                r=rows.pop((f.stem,gid))
                raw=z[gid][:,v]
                assert raw.shape==(h+ext,len(gap))
                t,i=(Y>=0).nonzero()
                a=raw[t,i];y=Y[t,i]
                jump=((Y[1:]<Y[:-1])&(Y[:-1]>=0))
                assert int(r['dec'])==len(t) and int(r['hit'])==sum_np(y==a)
                assert int(r['miss'])==sum_np(a<0) and int(r['rev'])==sum_np(jump)
                for j in (0,1,5,12):assert int(r['H'+(str(j) if j else '')])==sum_np(raw[h-1+j]==Y[-1])
                if ext==100:assert int(r['long_H100'])==sum_np(raw[-1]==Y[-1])
                if cnt%16==0:
                    right=(raw[h-1:h+12]==Y[-1])
                    F=Y[-1]
                    anchor=np.where(Y!=F,np.arange(1,h+1)[:,None],0).max(0)
                    assert int(r['anchor'])==sum_np(raw[anchor,np.arange(len(F))]==F)
                    on=right[0];final=right[-1];flips=np.diff(right,axis=0).sum(0)
                    assert sum_np(on&(flips>0))==int(r['everlost']) and sum_np(~on&(flips>=2))==int(r['relapse'])
                    assert sum_np(on&~final)==int(r['lost']) and sum_np(~on&final)==int(r['gained'])
                cnt+=1
        done.append((str(f.relative_to(ROOT)),sha(f)))
    assert not rows
    return done
def sum_np(x):return int(np.count_nonzero(x))
if __name__=='__main__':
    arrays=auditbank()
    if (ROOT/'traces').exists():
        with ProcessPoolExecutor(6) as pool:
            checks=dict(e for d in pool.map(check,sorted(json.loads((ROOT/'verified.json').read_text()))) for e in d)
        assert len(checks)==1176
        (ROOT/'traces.sha256.json').write_text(json.dumps(checks,sort_keys=True))
        print('checked',len(checks),sha(ROOT/'traces.sha256.json'))
        for f in ('counts.csv','deep_events.csv','sparse_events.csv','verified.json'):
            assert (ROOT/f).read_bytes()==lzma.decompress(base64.b64decode((ROOT/(f+'.b64')).read_text()))
