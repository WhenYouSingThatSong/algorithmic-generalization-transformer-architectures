"""Work on the machine holding the data. Print aggregate counts and seed statistics only."""
import csv,sys,statistics as S
from pathlib import Path
P=Path(__file__).resolve().parent
seeds=(42,1234,7,2024,2025,2026,7777)
def read(tag):
    rows=[]
    for p in sorted(P.glob(tag+'-*.csv')):
        with p.open() as f:
            rows.extend(csv.DictReader(f))
    return rows

def gradient():
    r=read("slope")
    assert len(r)==14*172
    for a in "CD":
        for layer in "12":
            for role,num in zip(("target","hold","update"),(256,222,73)):
                means=[]
                for sd in seeds:
                    q=[x for x in r if x["arm"]==a and x["layer"]==layer and x["role"]==role and int(x["seed"])==sd]
                    assert sum(int(x["n"]) for x in q)==num
                    means.append([sum(float(x[k]) for x in q)*1e6/32 for k in ("distance","parent","reach","total")])
                print(a,layer,role," ".join(f"{S.mean(v):.3f}({sum(x<0 for x in v)})" for v in zip(*means)))
def micro():
    r=read("local")
    assert len(r)==7*200,len(r)
    idx={(int(x["seed"]),x["arm"],x["part"],int(x["step"]),x["zone"],x["kind"],int(x["head"])):x for x in r}
    assert len(idx)==len(r)
    picks={}
    for sd in seeds:
        for a in "CD":
            rank=[float(idx[sd,a,"dev",50,"art","-1",i]["gap"]) for i in range(4)]
            picks[sd,a]=max(range(4),key=lambda i:rank[i])
    for a in "CD":
        print(a,"chosen",[picks[sd,a] for sd in seeds])
        for step,zone,sign in [(50,"art","-1"),(50,"art","1")]+[(t,k,w) for t in (5,50) for k in ("own","matched") for w in ("harm","replay","other","no_bad")]:
            rates=[]
            for sd in seeds:
                rows=[idx[sd,a,"rest",step,zone,sign,k] for k in range(5)]
                n=int(rows[0]["n"])
                if not n: continue
                def vals(m):return [float(x[m])/n for x in rows]
                z=picks[sd,a]
                hurt,saved,margin=map(vals,("hurt","saved","gap"))
                harm=[u-v for u,v in zip(hurt,saved)]
                assert len(set(vals("good")))==1
                rates.append([n,100*vals("good")[0],100*harm[z],100*(sum(harm[:4])-harm[z])/3,100*harm[-1],100*hurt[-1],100*saved[-1],margin[z],(sum(margin[:4])-margin[z])/3,margin[-1]])
            if not rates: continue
            print(step,zone,sign,int(sum(x[0] for x in rates))," ".join(f"{S.mean(v):.3f}" for v in list(zip(*rates))[1:]),"n",len(rates),"pick>rest/error",sum(x[2]>x[3] for x in rates),"pick>rest/margin",sum(x[7]>x[8] for x in rates),"all>0",sum(x[4]>0 for x in rates))
    return picks
def freeze(picks):
    r=read("freeze")
    assert len(r)==14*6*4*2,len(r)
    idx={(int(x["seed"]),x["arm"],x["part"],int(x["step"]),int(x["head"])):x for x in r}
    assert len(idx)==len(r)
    for a in "CD":
        for part in ("all","rest"):
            for step in (5,20,50,100):
                comp=[]
                for sd in seeds:
                    base=idx[sd,a,part,step,-1]
                    n=int(base["n"])
                    if part=="all":assert n==11230
                    j=picks[sd,a]
                    others=[idx[sd,a,part,step,h] for h in range(5)]
                    for o in others:
                        assert int(o["correct"])-int(base["correct"])==int(o["saved"])-int(o["hurt"])
                    def f(row,col="correct"):return 100*int(row[col])/n
                    def delta(k):return f(others[k])-f(base)
                    comp.append([f(base),f(base,"ref"),f(base,"different"),delta(j),S.mean(delta(k) for k in range(4) if k!=j),delta(4),f(others[4],"saved"),f(others[4],"hurt"),f(others[4],"held")-f(base,"held"),f(others[4],"h_end")-f(base,"h_end"),100*int(base["trace_mismatch"])/max(1,int(base["trace_n"]))])
                    if part=="rest" and step==100:print("seed",a,sd," ".join(f"{x:.3f}" for x in comp[-1]))
                print(a,part,step," ".join(f"{S.mean(v):.3f}" for v in zip(*comp)),sum(x[3]<x[4] for x in comp),sum(x[5]<0 for x in comp))
if __name__=="__main__":
    if "gradient" in sys.argv: gradient()
    if "micro" in sys.argv or "freeze" in sys.argv: picks=micro()
    if "freeze" in sys.argv: freeze(picks)
