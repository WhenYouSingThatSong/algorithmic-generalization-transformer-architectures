"""Run only the seven predeclared PLAN-014 S2-D01 pairs. No GPU scheduler."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import tempfile

import torch

from stage1_data import CachedGraphs, WIDE_CACHE
from stage1_followup import (OLD_RUNS, PLAN, REFERENCE, artifacts, audit_steps, check_probes,
                            digest, evaluate_case, historical_hashes, jsonl, load_data, load_model,
                            read_json, write)
from stage1_model import ModelConfig
from stage1_train import fit
from stage2_probes import soft_probes
from stage2_transfer import Policy, PROTOCOL, START

FIRST = (42, 1234)
SEEDS = (*FIRST, 7, 2024, 2025, 2026, 7777)
ROOT = PLAN.parent / "tmp/plan014-s2-d01"
CONFIG = ModelConfig("C", "scalar_fourier", 2, distance_head_type="classification")


def baseline_sha(seed):
    if seed in FIRST:
        return historical_hashes()["C-cls", seed]
    path = PLAN / "results-extra-frozen-s1" / f"clean-C-cls-s{seed}" / "done.json"
    ck = read_json(path)["checkpoint"]
    if (ck["cell"],ck["seed"],ck["file"],ck["epoch"]) != ("C-cls",seed,"last.pt",10):
        raise ValueError(f"Invalid C receipt {path}")
    return ck["sha256"]


def identity():
    files = [*PLAN.glob("stage2_*.py"), *PLAN.glob("stage1_*.py"), PLAN/"simulator.py"]
    return dict(protocol=PROTOCOL, cache_audit=digest(REFERENCE),
                code={p.name:digest(p) for p in sorted(files)},
                baselines={str(s):baseline_sha(s) for s in SEEDS})


def train_cache(cache, reference):
    for split in ("train","val_id"):
        data = CachedGraphs(cache,split,wide=True)
        if (len(data) != reference[split]["graphs"] or
                data.meta["payload_sha256"] != reference[split]["payload_sha256"]):
            raise ValueError(f"Wide {split} cache mismatch")


def check(args, reference):
    train_cache(args.cache,reference)
    for seed in SEEDS:
        path = args.c_runs/"C-cls"/f"seed-{seed}"/"last.pt"
        _,meta = load_model(path,"C-cls",seed,reference,"cpu",epoch=10,expected_sha=baseline_sha(seed))
        print("C-cls",seed,meta["sha256"],flush=True)
    receipt = args.root/"check.json"
    spec = identity()
    if receipt.exists() and read_json(receipt) != spec:
        raise ValueError("Different code or reference at this root")
    write(receipt,spec)
    print("PASS: train, val_id and all seven frozen C-cls E10 checkpoints")


def training_audit(run,seed):
    epochs = audit_steps(run,tf_only=False,last_only=True)
    weights = torch.load(run/"last.pt",map_location="cpu",weights_only=True)
    if (weights["intervention"] != Policy(seed).settings or weights["seed"] != seed
            or weights["selection"] != ["last.pt"] or weights["epoch"] != weights["epochs"] or weights["epoch"] != 10
            or weights["initial_lr"] != .001 or weights["splits_opened"] != ["train","val_id"]
            or weights["val_id"] != epochs[-1]["val_id"] or not weights["optimizer"]["state"]
            or weights["scheduler"]["last_epoch"] != 6250 or (run/"best_id.pt").exists()):
        raise ValueError("Invalid D E10 checkpoint")
    counts = defaultdict(Counter)
    eligible = total = 0
    for row in jsonl(run/"steps.jsonl"):
        if row["step"] < START:
            if "transfers" in row or "eligible_graphs" in row:
                raise ValueError("Early intervention")
            continue
        events = row["transfers"]
        n = row["eligible_graphs"]
        if (not len(events) <= n <= 32 or row["teacher_graph_rounds"] or
                len({e["graph"] for e in events}) != len(events)):
            raise ValueError(f"Invalid dose at {row['step']}")
        eligible += n
        total += len(events)
        for e in events:
            if (e["phase"] not in ("active","stable") or abs(e["delta"]) not in (1,2,5)
                    or e["target"] == e["donor"] or not 1 <= e["t"] <= row["graph_rounds"]//32):
                raise ValueError(f"Invalid site at {row['step']}")
            group = counts[e["phase"],e["delta"]]
            group.update(events=1, changed=e["changed"], target_ok=e["target_ok"],
                         donor_ok=e["donor_ok"], below_final=e["below_final"],
                         unreached=e["after_reach"]<.5, code_l2_sum=e["code_l2"], h_l2_sum=e["hidden_l2"])
    if not total:
        raise ValueError("D has no interventions")
    return dict(settings=weights["intervention"], eligible=eligible, events=total,
                exposure_graphs=(6251-START)*32,
                bins=[dict(phase=p,delta=d,**c) for (p,d),c in sorted(counts.items())],
                files={name:digest(run/name) for name in ("steps.jsonl","training.jsonl","last.pt","warmup.pt")})


def verify_pair(root,seed):
    path = root/"pairs"/f"seed-{seed}"
    meta = read_json(path/"done.json")
    if (meta["seed"] != seed or meta["spec_sha256"] != digest(root/"check.json")
            or meta["checkpoints"]["C"]["sha256"] != baseline_sha(seed)
            or meta["checkpoints"]["D"]["sha256"] != meta["training"]["files"]["last.pt"]
            or meta["files"] != artifacts(path)):
        raise ValueError(f"Invalid pair receipt {path}")
    return meta


def run(args,reference):
    from stage2_report import compare
    seed = args.seed
    if read_json(args.root/"check.json") != identity():
        raise ValueError("Check changed since preflight")
    if seed not in FIRST:
        for first in FIRST:
            verify_pair(args.root,first)
    name = f"seed-{seed}"
    run_dir = args.root/"runs"/name
    dest = args.root/"pairs"/name
    if dest.exists():
        verify_pair(args.root,seed)
        print(f"Verified existing {dest}, no retraining")
        return
    baseline = args.c_runs/"C-cls"/name/"last.pt"
    if digest(baseline) != baseline_sha(seed):
        raise ValueError(f"C changed: {baseline}")
    if not (run_dir/"last.pt").exists():
        train_cache(args.cache,reference)
        run_dir.mkdir(parents=True,exist_ok=False)
        fit(args.cache,run_dir,CONFIG,seed,10,32,.001,args.device,
            teacher_forcing_steps=1563,policy=Policy(seed))
    # An incomplete run fails here. Never restart or overwrite it automatically.
    audit = training_audit(run_dir,seed)
    paths = {"C":baseline,"D":run_dir/"last.pt"}
    checks = {"C":baseline_sha(seed),"D":audit["files"]["last.pt"]}
    models,checkpoints = {},{}
    for key,path in paths.items():
        models[key],ck = load_model(path,"C-cls",seed,reference,args.device,epoch=10,
                                    expected_sha=checks[key])
        checkpoints[key] = dict(ck,cell=f"{key}-cls")
    # First access to test sets, only after both immutable E10 identities are valid.
    data = load_data(args.cache,reference)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pair = Path(tmp)/name
        for key,model in models.items():
            out = pair/key
            out.mkdir(parents=True)
            print("Frozen",key,seed,flush=True)
            evaluate_case(model,data,args.device,out,"C-cls",seed,False,include_mean=True)
            check_probes(out,"C-cls",seed,False)
            soft_probes(model,data,args.device,out)
        compare(pair,data,seed)
        commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=PLAN,text=True).strip()
        write(pair/"done.json",dict(seed=seed,protocol=PROTOCOL,commit=commit,torch=str(torch.__version__),
              device=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else args.device,
              checkpoints=checkpoints,training=audit,spec_sha256=digest(args.root/"check.json"),
              files=artifacts(pair)))
        pair.rename(dest)
    verify_pair(args.root,seed)
    print("PASS",dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","run","report"))
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--cache",type=Path,default=WIDE_CACHE)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--c-runs",type=Path,default=OLD_RUNS)
    args = parser.parse_args()
    if (args.action=="run") != (args.seed is not None):
        parser.error("Specify --seed exactly for run")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    reference = read_json(REFERENCE)["splits"]
    if args.action == "check":
        check(args,reference)
    elif args.action == "run":
        run(args,reference)
    else:
        from stage2_report import deliver
        deliver(args.root,{s:verify_pair(args.root,s) for s in SEEDS})


if __name__ == "__main__":
    main()
