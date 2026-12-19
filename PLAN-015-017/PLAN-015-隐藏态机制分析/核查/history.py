from probe import *
def export(name,res):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
j=table('sel01/joint.csv')
q=idx([x for x in table('sel01/counts.csv') if x['section']=='s3'],'seed group')
for k,v in group(j,'seed group').items():
    if not k[1].endswith('neither'):assert total(v,'n')==int(q[k]['events'])
res=[]
for period in ['early','late']:
    for (sd,),v in group([x for x in j if x['group'].startswith(period) and not x['group'].endswith('neither')],'seed').items():
        d=dict(period=period,seed=sd)
        for tag in ['D1','D3','no_split']:
            t=[x for x in v if x['group'].endswith(tag)]
            d[tag+'_joint']=total([x for x in t if x['both_before']=='1'],'n')
            t=[x for x in t if x['both_before']=='0']
            d[tag+'_without']=total(t,'n')
            for a in ['D1','D3']:d[tag+'_without_end_'+a]=total(t,a+'_end')
        res.append(d)
export('sequence',res)
for k,v in group(res,'period').items():print(k, {key:total(v,key) for key in v[0] if key not in ('period','seed')})
z=table('miss01-review/probe.csv')
R=idx(table('obs01-review/probe.csv'),'task arm seed kind label')
for k,t in group(z,'task arm seed kind').items():
    r=R[k+('truth',)]
    assert total(t,'n')==int(float(r['test'])) and total(t,'hit')==int(float(r['hit']))
    assert abs(sum(float(x['sae']) for x in t)/total(t,'n')-float(r['mae']))<1e-5
for k,t in group([x for x in z if x['task']!='test_id' and x['subset']=='wrong_dist'],'task arm').items():
    B=idx(t,'seed kind')
    f,h,b=[[int(B[s,a]['hit'])/int(B[s,a]['n']) for s in sorted({x['seed'] for x in t})] for a in ['fields','h','both']]
    print(*k,*(round(median(v),4) for v in (f,h,b)),sum(j>i for i,j in zip(f,b)))
