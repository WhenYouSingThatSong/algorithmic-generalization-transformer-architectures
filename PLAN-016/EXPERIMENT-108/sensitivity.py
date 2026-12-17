"""Additional sensitivity checks. Only aggregate results are printed."""
from stats import *
def robust():
    rr=read("slope")
    for a in "CD":
        for layer in "12":
            for role in ("target","hold","update"):
                q=[x for x in rr if x["arm"]==a and x["layer"]==layer and x["role"]==role]
                for key in (("total","parent","distance") if role=="update" else ("total",)):
                    stat=[]
                    for sd in seeds:
                        v=[float(x[key])*1e6 for x in q if int(x["seed"])==sd]
                        total=sum(v)
                        trimmed=total-max(v,key=abs)
                        stat.append([total/32,trimmed/32,min(total-i for i in v)>0,
                                      max(total-i for i in v)<0])
                    print(a,layer,role,key,"raw/trim",*(round(S.mean(x),3) for x in list(zip(*stat))[:2]),"neg",sum(x[0]<0 for x in stat),sum(x[1]<0 for x in stat),"always+/always-",sum(x[2] for x in stat),sum(x[3] for x in stat))
def local():
    r=read('local')
    assert len(r)==1400
    for a in 'CD':
        for sd in seeds:
            q={(int(x['step']),x["zone"],x["kind"],int(x["head"])):x for x in r if x['arm']==a and int(x['seed'])==sd and x['part']=='rest'}
            dat=[]
            for t,z,k in [(50,"art","-1"),(50,"art","1"),(5,"own","harm"),(50,"own","harm")]:
                x=q[t,z,k,4]
                n=int(x['n'])
                dat.extend([n,round(100*(int(x['hurt'])-int(x['saved']))/n,2)])
            print(a,sd,*dat)
    for t in (5,50):
        for a in 'CD':
            rates=[]
            for sd in seeds:
                q=[x for x in r if int(x['step'])==t and int(x['seed'])==sd and x['arm']==a and x['part']=='rest' and x['zone']=='own' and x['kind']!='replay' and x['head']=='4']
                assert len(q)==3
                n,h,s,g=[sum(int(x[k]) for x in q) for k in ("n","hurt","saved","good")]
                rates.append([n,100*g/n,100*(g+s-h)/n,100*h/n,100*s/n])
            print(a,t,"n/before/after/hurt/saved",sum(x[0] for x in rates),*[round(S.mean(x),4) for x in list(zip(*rates))[1:]],"after < before",sum(x[2]<x[1] for x in rates))
def paired():
    r=read('freeze')
    assert len(r)==14*6*4*2
    for part in ('all','rest'):
        for t in (5,20,50,100):
            rates=[]
            for sd in seeds:
                row={(x['arm'],int(x['head'])):x for x in r if x['part']==part and int(x['seed'])==sd and int(x['step'])==t}
                n=int(row['C',-1]['n'])
                assert all(int(x['n'])==n for x in row.values())
                def acc(a,j,col='correct'):return 100*int(row[a,j][col])/n
                before=acc('D',-1)-acc('C',-1)
                after=acc('D',4)-acc('C',4)
                pair=[before,after,after-before]
                for a in 'CD':
                    pair.extend([acc(a,-1),acc(a,4),acc(a,4)-acc(a,-1),acc(a,-1,'different')])
                if t==100:print(part,sd,n,*[round(i,3) for i in pair])
                rates.append(pair)
            print(part,t,"means",*[round(S.mean(x),3) for x in zip(*rates)],"neg change gap/C/D",*[sum(x[i]<0 for x in rates) for i in (2,5,9)])
if __name__=="__main__":
    if "local" in sys.argv:local()
    if "robust" in sys.argv:robust()
    if "paired" in sys.argv:paired()
