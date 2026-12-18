from base import *
def readfile(file):
    p=D/file
    assert sha(p)==next(l.split()[2] for l in (p.parent/'checksums.txt').read_text().splitlines() if l.split()[0]==p.name)
    return rows(p)
raw=[e for e in readfile('natural/events.csv') if e['task']=='sparse']
for g,S in groups(raw,['seed']):
    path=Path('tmp/plan015-c-083')
    pin=next(e for e in readfile('natural/sources.csv') if e['file'].endswith('BF-'+g['seed']+'-sparse.npz'))
    f=Path(pin['file']);assert sha(f)==pin['digest']
    with np.load(f) as z:
        gids=z['graph'].tolist();L=z['logits'].astype('d');P=z['pred'];Y=z['target'];H=z['depth']
    for e in S:
        t,u,v=map(int,[e['t'],e['u'],e['v']]);t-=1
        i=gids.index(int(e['gid']))
        l=L[t,i,u]
        assert l.argmax()==P[t,i,u,0]
        p=1/np.exp(l-l.max()).sum()
        pu=1/np.exp(L[t,i,v]-L[t,i,v].max()).sum()
        e.update(conf=round(p,6),conf_v=round(pu,6),band='lt.75' if p<.75 else 'lt.95' if p<.95 else 'lt.99' if p<.99 else 'ge.99')
        put('sparse',**e)
for g,S in groups(raw,['prior','band']):
    put('confidence',**g,N=len(S),**{k:sum(int(x[k]) for x in S) for k in ['keep','follow','other']})
for key in ['band','seed phase delta history band','seed gid phase delta history shift band','seed gid phase delta history shift band current']:
    count=Counter()
    for g,S in groups(raw,key.split()):
        sides=[[v for v in S if v['prior']==c] for c in ['consistent','conflict']]
        wt=min(map(len,sides))
        if not wt:continue
        count['buckets']+=1;count['wt']+=wt
        for j,p in enumerate(sides):
            count['n'+str(j)]+=len(p)
            for k in ['follow','keep','other']:count[k+str(j)]+=wt*sum(int(v[k]) for v in p)/len(p)
    put('overlap',keys=key,**count)
G=readfile('dag2/events.csv')
for g,S in groups(G,['seed','stage']):
    c=Counter()
    for r in S:
        a,b,o,n=map(int,[r[k] for k in ('hold','fix','old','new')])
        c['select']+=a==o and b==n
        c['protect']+=a==o
        c['adopt']+=b==n
        c['other']+=(a not in (o,n) or b not in (o,n))
        c['empty']+=(a>=23 or b>=23)
    put('dag',**g,N=len(S),**c)
F=readfile('bf2/events.csv')
for g,S in groups(F,['task','seed']):
    ok=[r for r in S if int(r['eligible'])]
    put('bf',**g,N=len(S),same=sum(r['hold']==r['fix'] for r in S),maxlogit=max(float(r['diff']) for r in S),
        maxreach=max(float(r['reach_diff']) for r in S),eligible=len(ok),both_follow=sum(r['hold']==r['fix']==r['new'] for r in ok),
        both_select=sum(r['hold']==r['old'] and r['fix']==r['new'] for r in ok),upstream=sum(r['uhold']==r['uold'] and r['ufix']==r['unew'] for r in ok))
flush()
