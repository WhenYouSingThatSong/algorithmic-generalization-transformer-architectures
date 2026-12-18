"""Collect small artifacts from tmp or independently verify the checked-in 124 archive."""
import csv, json, io, hashlib, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
SEEDS=(2026,42,1234)
ARMS=('initial','ordinary','hold','semantic')
FIELDS='start use lost late missing ever any_lost stable long z full'.split()
OLD=HERE.parent/'EXPERIMENT-123'
T=(10,18,34,62)


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def binary(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def device_hash(path):
    data=path.read_text().replace("os.environ['CUDA_VISIBLE_DEVICES']=='6'",
                                 "os.environ['CUDA_VISIBLE_DEVICES']==os.environ['P017_SELECTED_GPU']")
    return hashlib.sha256(data.encode()).hexdigest()


def read(name):
    return json.loads((HERE/name).read_text())


def table(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    return out.getvalue()


def emit(file,text,write):
    path=HERE/file
    if write:
        with path.open('x',encoding='utf8',newline='') as f: f.write(text)
    else:
        assert path.read_text(encoding='utf8')==text, file


def collect():
    trains=[]; runs=[]; ledger=[]
    for seed in SEEDS:
        for arm in ARMS[1:]:
            key=f'{seed}-{arm}'
            train=read(key+'/pair.json')
            assert train['steps_sha']==binary(HERE/key/'steps.jsonl')
            assert train['checkpoint']==binary(HERE/key/'final.ckpt')
            trains.append(train)
        for arm in ARMS:
            path=HERE/f'eval-{seed}-{arm}'
            meta=read(path/'done.json')
            assert meta['cases']==binary(path/'cases.json')
            assert meta['trace']==binary(path/'trace.gz')
            runs.append(meta)
            groups={}
            for r in read(path/'cases.json'):
                k=(r['split'],r['version'],r['T'],r['w'])
                g=groups.setdefault(k,{})
                assert r['gid'] not in g
                g[r['gid']]=sum(int(r[field])<<i for i,field in enumerate(FIELDS))
            for (split,v,t,w),g in groups.items():
                lo=0 if split=='seen' else 124000
                assert sorted(g)==list(range(lo,lo+len(g)))
                ledger.append(dict(seed=seed,model=arm,split=split,version=v,T=t,w=w,
                                   masks=''.join(f'{g[k]:03x}' for k in sorted(g))))
    emit('events.csv',table(ledger),True)
    summary=dict(trains=trains,runs=runs,fields=FIELDS,ledger=binary(HERE/'events.csv'))
    emit('archive.json',json.dumps(summary,indent=1)+'\n',True)


def unpack(hexdigits):
    assert len(hexdigits)%3==0
    for j in range(0,len(hexdigits),3):
        x=int(hexdigits[j:j+3],16)
        assert x < 1<<len(FIELDS)
        r={k:(x>>i)&1 for i,k in enumerate(FIELDS)}
        assert r['use']==r['start']-r['lost']+r['late']
        assert r['lost']==(r['start'] and not r['use'])
        assert r['any_lost']==r['ever']-r['use']
        assert r['stable']<=min(r['start'],r['use']) and r['full']<=r['z']
        assert not r['start'] or not r['missing']
        yield r


def compare(a,b):
    # b vs a
    both=a['start'] and b['start']
    long=a['long'] and b['long']
    return dict(n=1,z_gain=b['z'] and not a['z'],z_cost=a['z'] and not b['z'],
                long_gain=b['long'] and not a['long'],long_cost=a['long'] and not b['long'],
                start_both=both,prevent=both and a['lost'] and not b['lost'],
                new_loss=both and not a['lost'] and b['lost'],
                lost_ref=both and a['lost'],lost_cur=both and b['lost'],
                long_both=long,z_ref=long and a['z'],z_cur=long and b['z'],
                rescued=long and both and a['lost'] and b['use'] and not a['z'] and b['z'],
                harmed=long and both and b['lost'] and a['use'] and a['z'] and not b['z'])


def check(write):
    a=read('archive.json')
    assert a['ledger']==sha(HERE/'events.csv') and a['fields']==FIELDS
    tr={(r['seed'],r['arm']):r for r in a['trains']}
    runs={(r['seed'],r['arm']):r for r in a['runs']}
    assert len(tr)==len(a['trains'])==9 and len(runs)==len(a['runs'])==12
    for seed in SEEDS:
        for arm in ARMS[1:]:
            r=tr[seed,arm]
            for k in ('source_sha','gpu_rng','first_solve'):
                assert r[k]==tr[seed,'ordinary'][k]
            for k in ('train','batch_order','event_plan','config','optimizer','post_seed'):
                assert r[k]==tr[2026,'ordinary'][k]
            assert r['script'] in (sha(HERE/'train_pair.py'),device_hash(HERE/'train_pair.py')) and r['post_seed']==20261117
            assert r['solve_weight']==(1 if arm=='ordinary' else .5)
            d=r['budget']
            assert d['steps']==393 and d['graph_presentations']==3072
            assert d['recipient_sample_forwards']==40284 and d['donor_sample_forwards']==12298
            assert d['scheduled_events']==1489 and d['injected_events']==1489*(arm=='semantic')
            assert r['checkpoint']==runs[seed,arm]['ckpt'] and r['source_sha']==runs[seed,'initial']['ckpt']
        for arm in ARMS:
            r=runs[seed,arm]
            assert r['code'] in (sha(HERE/'eval_pair.py'),device_hash(HERE/'eval_pair.py'))
            assert r['hashes']==runs[2026,'initial']['hashes']
            assert r['rounds']==21120+47616*(seed==2026 and not r['old_reused'])
    with (HERE/'events.csv').open() as f: raw=list(csv.DictReader(f))
    groups={}
    for r in raw:
        k=(int(r['seed']),r['model'],r['split'],r['version'],int(r['T']),int(r['w']))
        assert k not in groups
        groups[k]=list(unpack(r['masks']))
    assert len(groups)==len(raw)==384
    counts=[]; pairs=[]
    for seed in SEEDS:
        for split in (('seen','new') if seed==2026 else ('new',)):
            for v in ('base','equal'):
                for t in T:
                    for w in (0,t//2-1,t-3):
                        base=dict(seed=seed,split=split,version=v,T=t,w=w)
                        for i,arm in enumerate(ARMS):
                            g=groups[seed,arm,split,v,t,w]
                            assert len(g)==(64 if split=='seen' else 16 if t<34 else 32)
                            stats={f:sum(r[f] for r in g) for f in FIELDS}
                            if w==0: assert stats['lost']==stats['late']==stats['any_lost']==0
                            counts.append(dict(**base,model=arm,n=len(g),**stats))
                            if i:
                                prior=ARMS[i-1]
                                before=groups[seed,prior,split,v,t,w]
                                comp=[compare(x,y) for x,y in zip(before,g,strict=True)]
                                pairs.append(dict(**base,ref=prior,model=arm,
                                    **{k:sum(r[k] for r in comp) for k in comp[0]}))
    emit('counts.csv',table(counts),write)
    emit('pairs.csv',table(pairs),write)
    if OLD.exists():
        history={(r['arm'],r['version'],int(r['T']),int(r['wait'])):r
                 for r in csv.DictReader((OLD/'counts.csv').open())}
        for r in counts:
            if r['split']!='seen' or not runs[r['seed'],r['model']]['old_reused']: continue
            x=history[r['model'],r['version'],r['T'],r['w']]
            for k in ('start','late','use','lost','z'): assert r[k]==int(x[k])
            assert r['long']==int(x['long_ok']) and r['ever']==r['n']-int(x['never'])
    print('PASS',len(tr),'train',len(runs),'eval',sum(len(g) for g in groups.values()),'cases',len(counts),len(pairs))


if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['collect']: collect()
    check(sys.argv[1:] in (['tables'], ['collect']))
