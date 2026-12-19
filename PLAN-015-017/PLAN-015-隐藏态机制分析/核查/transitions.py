from probe import *
J=idx(table('sel01/joint_sites.csv'),'sid')
Sites=idx(table('sel01/sites.csv'),'sid')
K=idx(table('summary01/keys.csv'),'sid arm')
P=group(table('summary01/path.csv'),'sid arm')
cnt=defaultdict(Counter)
for (sid,),r in J.items():
    q=Sites[sid,];g=q['group']
    if g.endswith('no_split') or K[sid,'D1']['aligned']!='True':continue
    a=g.split('_')[-1]
    v=sorted(P[sid,a],key=lambda x:int(x['t']))
    isfirst=r['both_before']=='0'
    assert isfirst==all(x['fr']!=x['truth'] for x in v[:-1])
    u=cnt[g.split('_')[0],a,isfirst]
    u['n']+=1
    u['constant_truth']+=int(v[-2]['truth']==v[-1]['truth'])
    u['no_update']+=int(v[-1]['fr']==v[-2]['fr'])
    u['prev_right']+=int(v[-2]['fr']==v[-2]['truth'])
with open('transitions.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['period','right_arm','first_return','n','constant_truth','no_update','prev_right'])
    for k,v in sorted(cnt.items()):w.writerow(list(k)+list(v.values()))
R=table('summary01/seedwise.csv')
for arm,part in [('D1','early_D3'),('D3','early_D1')]:
    d=idx([r for r in R if r['section']=='s3' and r['arm']==arm and r['part']==part],'seed pos mode')
    for sd in {k[0] for k in d}:
        for pos,m in [('1','exact'),('0','block0')]:
            r=d[sd,pos,m]
            assert r['n']==d[sd,'0','h']['n'] and int(r['gained'])>int(d[sd,'0','h']['gained'])
for sd in {x['seed'] for x in R}:
    r=idx([x for x in R if x['section']=='s4' and x['seed']==sd and x['pos']=='0' and x['mode']=='zero'],'arm part')
    assert int(r['C','clean_keep']['lost'])>int(r['D2','clean_keep']['lost'])
    assert int(r['C','clean_C_bad']['gained'])>0
print('verified trajectory categories and paired seed signs')
