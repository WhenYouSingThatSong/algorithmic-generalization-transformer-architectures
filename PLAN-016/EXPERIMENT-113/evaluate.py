"""Read only audited E10 weights. Use the historical H+100 evaluation unchanged."""
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from release import require_release
if __name__ == "__main__":
    require_release(ROOT)
from worker import manifest, REFDATA, P, sha, write, check, SEEDS
from worker import ARMS, Policy, CFG, LoopModel, asdict, torch
from frozen_long import graphs,calculate,inventory,read,rows,load_model,SPLITS,EXTRA

def verify_code():
    check(manifest()==read(ROOT/"spec.json"),"training specification changed")
    old=read(Path("tmp/plan014-frozen-h100-v1/spec.json"))
    for name,h in old["code"].items():
        check(sha(P/name)==h,name)
    check(tuple(old["splits"])==SPLITS and old["horizon"]==EXTRA==100,"protocol")

def run(arm,hold,seed):
    check(arm in ARMS and hold=="short" and seed in SEEDS,"configuration")
    run=ROOT/"runs"/f"{arm}-{hold}-{seed}"
    trained=read(run/"trained.json")
    check((trained["arm"],trained["hold"],trained["seed"])==(arm,hold,seed),"training identity")
    weight=trained["hashes"]["last.pt"]
    check(sha(run/"last.pt")==weight,"weight")
    ck=torch.load(run/"last.pt",weights_only=True,map_location="cpu")
    check(ck["epoch"]==10 and ck["seed"]==seed and ck["config"]==asdict(CFG)
        and ck["intervention"]==Policy(seed,arm).settings and ck["scheduler"]["last_epoch"]==6250 and
        ck["split_payload_sha256"]=={k:REFDATA[k]["payload_sha256"] for k in ("train","val_id")},"E10")
    model=LoopModel(CFG)
    model.load_state_dict(ck["model"],strict=True)
    model=model.to("cuda").eval().requires_grad_(False)
    args=SimpleNamespace(data=Path("tmp"))
    results=[]
    for split in SPLITS:
        path=run/split
        path.mkdir(exist_ok=False)
        result=calculate(path,model,graphs(args,split),split,arm,seed,"cuda",EXTRA)
        table=rows(path/"rounds.csv")
        check(len(table)==202 and {(r["mode"],int(r["offset"])) for r in table}==
              {(m,t) for m in ("FR","TF") for t in range(101)},split)
        check(all(int(x['nodes'])=={'test_id':11032,'sparse':11230,'depth20':46618}[split] for x in table),'denominator')
        write(path/"done.json",dict(files=inventory(path),checkpoint=weight,hold=hold,**result))
        results.append(dict(split=split,receipt=sha(path/"done.json")))
    write(run/"evaluated.json",dict(results=results,checkpoint=weight,code=sha(Path(__file__))))

if __name__=="__main__":
    verify_code()
    if sys.argv[1]=="check":
        print("PASS code and protocol")
    else:
        run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
