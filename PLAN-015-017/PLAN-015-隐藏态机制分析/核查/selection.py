from probe import *
from denom import get_graphs
s=table('sel01/sites.csv')
P=idx(s,'sid')
def target_meta():
    events=group(s,'task g')
    truth={}
    for task in expected:
        for g,n,src,h,Y in get_graphs(task):
            for r in events.get((task,str(g)),[]):
                v,t,l,u=[int(r[k]) for k in ['v','t','initial','end']]
                assert v!=src and 0<=v<n and 1<=l<=t<u
                a=Y[:,v];anchor=next(i for i,y in enumerate(a) if y==a[-1])
                reach=next(i for i,y in enumerate(a) if y>=0)
                groupname=r['group']
                y=a[min(t,h)];yn=a[min(t+1,h)]
                assert y>=0
                if r['section']=='s2':
                    assert (l,u)==(t,t+1) and t<h+(12 if task=='sparse' else 4)
                    assert (t>(10 if task=='depth20' else h))==groupname.startswith('late')
                    if groupname.endswith('down'):assert yn<y
                    if groupname.endswith('keep'):assert yn==y
                elif r['section']=='s3':
                    assert task=='depth20' and (l,u)==((reach,anchor) if groupname.startswith('early') else (anchor,h))
                else:
                    assert task=='sparse' and l==anchor and u==h+12
                truth[r['sid']]=(y,yn)
    return truth
if __name__=='__main__':
    cols='task seed section owner group'
    gr=group(s,cols)
    cnt=idx(table('sel01/counts.csv'),cols)
    assert set(gr)<=set(cnt)
    for k,r in cnt.items():
        n=int(r['chosen']);x=gr.get(k,[])
        assert int(r['events'])>=int(r['graphs']) and n==min(int(r['graphs']),12 if r['section']=='s2' else 16)
        assert len(x)==len(set(v['g'] for v in x))==n
    assert len(target_meta())==len(P)==8245
    for k,v in sorted(group(s,'task section').items()):
        print(k,len(v),'graphs',len(set(r['g'] for r in v)),Counter(r['group'].split('_')[0] for r in v))
