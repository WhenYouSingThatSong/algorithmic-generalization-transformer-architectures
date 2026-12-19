from stats import *
def check():
    r=read("shared")
    assert len(r)==784,len(r)
    idx={(int(x["seed"]),int(x["step"]),x["src"],x["part"],x["mode"]):x for x in r}
    assert len(idx)==len(r)
    modes=("none","a1","v1","av1","a2","v2","av2")
    for t in (5,50):
        for src in "CD":
            for part in ("raw","both","aligned","only"):
                vals=[]
                for sd in seeds:
                    q=[idx[sd,t,src,part,m] for m in modes]
                    n=int(q[0]['n'])
                    assert all(int(x['n'])==n and int(x['D'])-int(x['C'])==int(x['onlyD'])-int(x['onlyC']) for x in q)
                    if n==0:continue
                    c,d=([100*int(x[a])/n for x in q] for a in "CD")
                    vals.append([n,c[0],d[0],d[0]-c[0],*[s[i]-s[0] for s in (c,d) for i in range(1,len(s))]])
                    if part=='both':print('seed',t,src,sd,n,round(c[0],2),round(d[0],2))
                if not vals:continue
                print('avg',t,src,part,len(vals),sum(x[0] for x in vals),*[round(S.mean(x),3) for x in list(zip(*vals))[1:]],"npos",*[sum(v>0 for v in x) for x in list(zip(*vals))[3:]])
if __name__=="__main__":check()
