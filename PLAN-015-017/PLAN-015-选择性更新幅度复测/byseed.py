from pathlib import Path
import csv,collections as c
p=Path(__file__).parent
arms="C TF-C D1 D2 D3".split()
summary=c.defaultdict(c.Counter)
for split in ['test_id','sparse','depth20']:
    for seed in [7,42,1234,2024,2025,2026,7777]:
        def load(a):
            with (p/'runs'/f'{a}-{seed}'/(split+'pair.csv')).open() as f:return list(csv.DictReader(f))
        sites=c.defaultdict(list)
        for records in zip(*map(load,arms),strict=True):
            r=records[0]
            if r['f']=='edge' and all(s['ok']=='1' for s in records):sites[(r['gid'],r['left'])].append(records)
        for rr in sites.values():
            if len(rr)!=4:continue
            for rows in rr:
                for a,r in zip(arms,rows):
                    o,n,x,y=map(int,[r[k] for k in ['orig','change','a','b']])
                    d=abs(n-o)
                    z=summary[a,d,seed]
                    z['N']+=1
                    z['right']+=int(x==o and y==n)
                    z['third']+=int(x not in [o,n] or y not in [o,n])
                    z['interior']+=int(any(min(o,n)<v<max(o,n) for v in (x,y)))
                    z['miss']+=int(-1 in (x,y))
                    z['same']+=int(x==y)
                    z['dir']+=int(x>=0 and y>=0 and (y-x)*(n-o)>0)
                    z['rev']+=int(x>=0 and y>=0 and (y-x)*(n-o)<0)
                    z['within1']+=int(x>=0 and y>=0 and abs(x-o)<=1 and abs(y-n)<=1)
                    z['nearer']+=int(x>=0 and y>=0 and abs(x-o)<abs(x-n) and abs(y-n)<abs(y-o))
                    z['flip']+=int(x==n and y==o)
                    z['follow']+=int(x==y==n)
                    z['keep']+=int(x==y==o)
                    for b,target,wrong,pred in [('hold',o,n,x),('update',n,o,y)]:
                        z[b+'_wrong']+=int(pred==wrong)
                        z[b+'_third']+=int(pred not in (wrong,target))
                        z[b+'_off1']+=int(pred>=0 and pred not in (wrong,target) and abs(pred-target)==1)
with (p/'dirs.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=['arm','delta','seed']+list(z),lineterminator='\n')
    w.writeheader()
    for (a,d,seed),q in sorted(summary.items()):
        assert q['N']==q['right']+q['third']+q['flip']+q['follow']+q['keep']
        w.writerow(dict(arm=a,delta=d,seed=seed,**q))
