from summarize import *
def main():
    m='机制/'
    tasks=['depth32','sparse128']
    data={}
    for name in tasks:
        with np.load(ROOT/'bank'/(name+'.npz')) as d:
            for gid,s,h,b,v,z,gap,ext in refs(name)[:16]:
                data[gid]=(s,h,d['z'+gid],d['u'+gid],d['w'+gid])
    sites={r['sid']:r for r in readfile(m+'sel01/sites.csv')}
    M={};L=defaultdict(set)
    for r in readfile(m+'tables01/before.csv'):
        a=r['arm'];i=r['sid'];q=sites[i];s,h,y,u,w=data[q['g']]
        L[i].add(r['aligned'])
        t=int(q['t']);v=int(q['v']);j=int(r['where'])
        assert int(r['y0'])==y[min(t,h),v] and int(r['y1'])==y[min(t+1,h),v] and int(r['truth'])==y[min(t,h),j]
        if r['pos']=='0':assert j==v
        else:
            assert j!=s and j!=v and y[min(h,t),j]>=0
            assert y[min(h,t),j]+w[v,u[v]==j].item()==int(r['y1'])
        M[i,a,r['pos']]=r
    assert len(L)==len(sites) and all(len(x)==1 for x in L.values())
    print('matched',Counter(next(iter(v)) for v in L.values()))
    G=defaultdict(Counter);modes=set()
    for r in readfile(m+'tables01/changes.csv'):
        a=r['arm'];i=r['sid'];pos=r['pos'];step=int(r['d']);q=sites[i]
        rr=M[i,a,pos]
        t=int(q['t']);v=int(q['v']);s,h,y,u,w=data[q['g']]
        assert rr['seed']==q['seed'] and int(r['y'])==y[min(t+step,h),v]
        assert int(r['edges'])==int(((u==v)&(w!=0)).sum()-((u[s]==v)&(w[s]!=0)).sum())
        if step==1:assert int(r['fr'])==int(rr['fr1'])
        mode=r['mode']
        if mode=='orig':assert int(r['pred'])==int(r['fr']) and int(r['new'])==int(r['fixed'])==0
        modes.add((i,a,pos,mode,step))
        if rr['aligned']!='True':continue
        g=q['group'] if q['task']=='sparse128' else q['period']+'_'+q['side']
        hit=int(r['pred']==r['y']);base=int(r['fr']==r['y'])
        G[q['task'],g,a,pos,mode,str(step)].update(dict(n=1,base=base,post=hit,gain=max(0,hit-base),loss=max(0,base-hit),new=int(r['new']),fixed=int(r['fixed'])))
    print('operations x rounds',len(modes))
    for r in readfile(m+'change_summary.csv'):
        if r['coverage']!='aligned':continue
        k=tuple(r[x] for x in 'task part arm pos mode d'.split())
        c=G.pop(k)
        assert all(int(r[f])==t for f,t in c.items())
        if k[1] in ('clean_C_bad','clean_keep') and k[2]=='C' and k[3]=='0' and k[4] in ('zero','old','h'):print(k,c['n'],c['base'],c['post'],c['new'])
    assert not G
if __name__=='__main__':main()
