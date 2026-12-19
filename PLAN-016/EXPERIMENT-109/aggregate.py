"""Read only counters. Preserve denominators, signed changes and both transition directions."""
import csv,sys,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEEDS=(42,1234,7,2024,2025,2026,7777)
SPLITS=("sparse","depth20")
CASES=[("advance",r) for r in ("unchanged","reject1","accept1","acceptMore")]+[(p,r) for p in ("H+0","H+5","H+50") for r in ("unchanged","reject1")]
MODES=("intact","self","in","both")
def digest(sp):
    files={s:ROOT/f"roles-{sp}-{s}.csv" for s in SEEDS}
    rows=[r for s in SEEDS for r in csv.DictReader(files[s].open())]
    by={(int(r["seed"]),r["phase"],r["role"],r["part"],r["mode"],r["arm"]):r for r in rows}
    assert len(by)==len(rows)
    for part in ("common","all","stable_history"):
        for p,k in CASES:
            for s in SEEDS:
                for a in "CD":
                    rec=dict(split=sp,phase=p,role=k,part=part,seed=s,arm=a)
                    for m in MODES:
                        r=by.get((s,p,k,part,m,a))
                        n=int(r['n']) if r else 0
                        assert rec.get("n",n)==n
                        rec['n']=n
                        for field in ("correct","old","missed","lost","saved"):
                            rec[m+"_"+field]=int(r[field]) if r else 0
                        assert rec[m+"_correct"]-rec["intact_correct"]==rec[m+"_saved"]-rec[m+"_lost"]
                    yield rec
def summary(rows):
    for sp in SPLITS:
        for p,k in CASES:
            out=[]
            for s in SEEDS:
                both={q["arm"]:q for q in rows if q["split"]==sp and q["phase"]==p and q["role"]==k and int(q["seed"])==s}
                c,d=both['C'],both['D']
                n=int(c['n']);assert n==int(d['n'])
                if not n:continue
                def val(x,f):return 100*int(x[f])/n
                def dif(x,m):return val(x,m+"_correct")-val(x,"intact_correct")
                out.append([n,val(c,"intact_correct"),val(d,"intact_correct"),
                        val(d,"intact_correct")-val(c,"intact_correct"),val(c,"intact_old"),val(d,"intact_old"),
                        *[dif(x,m) for x in (c,d) for m in MODES[1:]]])
            if out:
                yield [sp,p,k,sum(x[0] for x in out),len(out),*[round(st.mean(x),3) for x in list(zip(*out))[1:]],
                      *[sum(x[i]>0 for x in out) for i in (3,9,10,11)],*[sum(x[i]<0 for x in out) for i in (3,9,10,11)]]
def emit(rows):
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows)
if __name__=="__main__":
    if sys.argv[1]=="extract":
        emit([r for sp in SPLITS for r in digest(sp)])
    else:
        q=[r for r in csv.DictReader((ROOT/"counts.csv").open()) if r["part"]==sys.argv[1]]
        w=csv.writer(sys.stdout,lineterminator="\n")
        w.writerow("split phase role n seeds C D gap oldC oldD selfC inC bothC selfD inD bothD gapPos selfPos inPos bothPos gapNeg selfNeg inNeg bothNeg".split())
        w.writerows(summary(q))
