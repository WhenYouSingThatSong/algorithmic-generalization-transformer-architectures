from probe import *
rows=table('sel01/counts.csv')
seeds=[]
for (sd,),t in group([x for x in rows if x['section']=='s4'],'seed').items():
    d={r['group']:int(r['events']) for r in t}
    assert len(d)==8
    z=dict(seed=sd,total=sum(d.values()),**d)
    assert d['clean_C_bad']>d['clean_D2_bad'] and d['other_C_bad']>d['other_D2_bad']
    seeds.append(z)
with open('sparse.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=seeds[0]);w.writeheader();w.writerows(seeds)
print({k:total(seeds,k) for k in seeds[0] if k!='seed'})
