"""PLAN-014 frozen extension. No optimizer, training dispatch or checkpoint writes."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from stage1_codebook_eval import write_csv
from stage1_data import CachedGraphs
from stage1_frozen import PLAN, REFERENCE, load_model
from frozen_long_trace import EXTRA, check, count_replay, trace
from frozen_long_metrics import aggregate
from frozen_long_probes import numerical, short_probes, sparse_hidden, zero_base

SEEDS = (42, 1234, 7, 2024, 2025, 2026, 7777)
ARMS = ("C", "D", "A", "C0", "TF-C")
SPLITS = ("test_id", "sparse", "depth20")
D01 = PLAN / "results-s2-d01"
# Prior run 5680951. Pin the original execution-side bytes, including CSV line endings.
PRIOR_SPEC = "f240014aa6de813f896f8dbb191befd6669f74743fdece844fb8bdcb482bcd96"
PRIOR_GATE = "3b53e12580ae6c2516298dc8fa6b00160b6c6aaec04dab00821ca18455bb1b1e"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False, ensure_ascii=False, indent=2)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def inventory(path):
    return {f.relative_to(path).as_posix():sha(f) for f in sorted(path.rglob("*"))
            if f.is_file() and f != path/"done.json"}


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def sources(arm, seed, d01=D01):
    """Independent immutable receipts for E10 identity and historical replay."""
    tf = arm == "TF-C"
    cell = ("C" if tf or arm == "D" else arm)+"-cls"
    if arm == "D":
        case = d01/f"seed-{seed}"
        meta = read(case/"done.json")
        ck = meta["checkpoints"]["D"]
        check(meta["seed"] == seed and meta["protocol"] == "plan014-s2-d01-full-clean-v1"
              and ck["sha256"] == meta["training"]["files"]["last.pt"], "D identity")
        history = case/"D/follow-rollout.csv"
    elif seed in (42, 1234):
        root = PLAN/"results-followup-s1"
        case = root/("tf-eval" if tf else "frozen")/f"{cell}-s{seed}"
        ck = read(case/"done.json")["checkpoint"]
        history = root/("tf-report" if tf else "frozen-report")/"follow-rollout.csv"
    else:
        case = PLAN/"results-extra-frozen-s1"/f"{'tf' if tf else 'clean'}-{cell}-s{seed}"
        ck = read(case/"done.json")["checkpoint"]
        history = case/"follow-rollout.csv"
    check((ck["seed"], ck["cell"], ck["file"], ck["epoch"]) ==
          (seed, "D-cls" if arm == "D" else cell, "last.pt", 10), "E10 metadata")
    return cell, ck["sha256"], history


def get_model(args, arm, seed, device):
    cell, expected, _ = sources(arm,seed)
    root = args.data
    base = root/"plan014-wide-full"/cell
    if arm == "TF-C":
        base = root/("plan014-followup/tf-runs" if seed in (42,1234) else "plan014-extra-tf")/cell
    if arm == "D":
        base = args.d_root/"runs"
    return load_model(base/f"seed-{seed}/last.pt", cell, seed, read(REFERENCE)["splits"], device,
                      epoch=10, expected_sha=expected, tf_only=arm=="TF-C")[0]


def graphs(args, split):
    data = CachedGraphs(args.data/"plan014-stage1-wide-cache",split,wide=True)
    expected = read(REFERENCE)["splits"][split]
    check(len(data) == expected["graphs"] == 500 and
          data.meta["payload_sha256"] == expected["payload_sha256"], f"cache {split}")
    ex = data[:]
    check(all((e.distance[-1] >= 0).all() and e.distance.max() < 144 and
              np.array_equal(e.distance[-1], e.distance[-2]) for e in ex), "incompatible graph")
    return ex


def historical(arm, seed, split, d01=D01):
    cell, _, path = sources(arm, seed, d01)
    expected = {}
    for r in rows(path):
        if (r["split"] != split or r.get("cell",cell) != cell or int(r.get("seed",seed)) != seed):
            continue
        key = (r["axis"], r["index"], r["bucket"])
        check(key not in expected, "historical duplicate")
        expected[key] = r
    check(len(expected) > 50, f"missing reference {arm}/{seed}/{split}")
    return expected


def compare(totals, expected, path):
    check(totals.keys() == expected.keys(), f"replay coverage {totals.keys() ^ expected.keys()}")
    diffs = []
    for key, counter in sorted(totals.items()):
        for field, value in counter.items():
            ref = int(expected[key][field])
            if ref != value:
                diffs.append(dict(axis=key[0],index=key[1],bucket=key[2],field=field,
                                  expected=ref,observed=value))
    if diffs:
        write_csv(path/"differences.csv",diffs,[])
        raise ValueError(f"historical mismatch, inspect {path}")
    return sum(map(len, totals.values()))


def collect(model, examples, device, extra, *, extended):
    totals = defaultdict(Counter)
    stats = {m:defaultdict(int) for m in ("FR", "TF")}
    db = {m:{} for m in stats}
    signals, periods = [], []
    for i in range(0, len(examples), 32):
        group = examples[i:i+32]
        for mode in db:
            result = trace(model, group, device, extra, mode, diagnostics=extended)
            if extended:
                raw, sums, labels, names, periodic = result
                for key,x in sums.items():
                    stats[mode][key] += x
                periods.extend(dict(mode=mode,graph=s,period=p) for s,p in periodic)
            else:
                raw = result
            for j,ex in enumerate(group):
                db[mode][str(ex.seed)] = raw[:ex.depth+extra,j,:len(ex.neighbors)].copy()
        for ex in group:
            count_replay(ex, *(db[m][str(ex.seed)] for m in db), totals)
    if extended:
        for mode in stats:
            for (axis,t), arr in stats[mode].items():
                for name, row in zip(names, arr):
                    signals.append(dict(mode=mode,axis=axis,t=t,group=name,
                                        **dict(zip(labels, row.tolist()))))
    return db, totals, signals, periods


def calculate(path, model, examples, split, arm, seed, device, extra, *, probe_count=100,
              reference=None, verbose=True):
    start = time.monotonic()
    db, totals, signals, periods = collect(model,examples,device,extra,extended=True)
    for mode in db:
        np.savez_compressed(path/f"{mode}.npz", **db[mode])
    n = compare(totals,reference,path) if reference is not None else None
    output = dict(signals=signals, state_period=periods)
    for mode,traces in db.items():
        metrics = aggregate(examples,traces,extra,path,mode)
        for field,items in metrics.items():
            output.setdefault(field,[]).extend(dict(mode=mode,**item) for item in items)
    output["replay"] = [dict(axis=a,index=t,bucket=b,**v) for (a,t,b),v in totals.items()]
    output["repeat"] = numerical(model,examples,device,db["FR"],extra)
    if arm in ("C","D"):
        output.update(short_probes(model,examples,device,db["FR"],split,path,count=probe_count))
        if split != "depth20":
            output["zero_base"] = zero_base(model,examples,device,db["FR"],path)
        if split == "sparse":
            output["hidden"] = sparse_hidden(model,examples[:probe_count],device)
    for key,items in output.items():
        if items:
            write_csv(path/(key+".csv"),items,[])
    elapsed = time.monotonic()-start
    if verbose:
        print(arm,seed,split,"complete",round(elapsed,1),"s",flush=True)
    return dict(seed=seed, arm=arm, split=split, duration=elapsed, historical_checks=n,
                graphs=len(examples), probes=probe_count if arm in ("C","D") else 0,
                through=extra, bytes=sum(p.stat().st_size for p in path.iterdir()))


def specification(args):
    code = {p.name:sha(p) for p in sorted(PLAN.glob("*.py"))
            if p.name.startswith(("frozen_long","stage1_", "graph_data", "simulator"))}
    pins = {}
    for seed in SEEDS:
        for arm in ARMS:
            _,weight,ref = sources(arm,seed)
            pins[f"{arm}-{seed}"] = dict(weight=weight,history=sha(ref))
    check(len({item["weight"] for item in pins.values()}) == 35, "duplicate checkpoint")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PLAN, text=True).strip()
    return dict(protocol="plan014-frozen-h100-v1",commit=commit,code=code,pins=pins,cache=sha(REFERENCE),
                payloads={s:read(REFERENCE)["splits"][s]["payload_sha256"] for s in SPLITS},
                prior_spec=PRIOR_SPEC, prior_replay=PRIOR_GATE,
                data=str(args.data.resolve()),d_root=str(args.d_root.resolve()),
                torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
                precision=torch.get_float32_matmul_precision(),dtype=str(torch.get_default_dtype()),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, horizon=EXTRA, batch=32,
                seed_order=list(SEEDS),splits=list(SPLITS),arms=list(ARMS))


def verify(path, spec_id):
    info = read(path/"done.json")
    check(info["spec"] == spec_id and info["files"] == inventory(path), f"changed case {path}")
    return info


def verify_gate(root, spec_id):
    receipt = verify(root, spec_id)
    check(receipt["cases"] == 105, "incomplete case count")
    for seed in SEEDS:
        for arm in ARMS:
            for split in SPLITS:
                key = f"{arm}-{seed}-{split}"
                case = read(root/key/"done.json")
                check((case["seed"],case["arm"],case["split"],case["spec"]) ==
                      (seed,arm,split,spec_id) and case["historical_checks"] > 0, key)


def verify_prior(root, current):
    """Never edit or relabel a previous receipt. New trajectories recheck all H+50 counters."""
    prior = root/"plan014-frozen-long-v1"
    check(sha(prior/"spec.json")==PRIOR_SPEC and sha(prior/"replay/done.json")==PRIOR_GATE,
          "different H+50 receipt")
    old = read(prior/"spec.json")
    for key in ("pins", "payloads", "cache", "torch", "cuda", "precision", "dtype",
                "matmul_tf32", "batch", "seed_order", "splits", "arms", "device"):
        check(current[key]==old[key], f"H+50 reference differs: {key}")
    for name, digest in old["code"].items():
        if not name.startswith("frozen_long"):
            check(current["code"].get(name)==digest, f"changed dependency: {name}")
    verify_gate(prior/"replay",PRIOR_SPEC)
    checks = sum(read(p)["historical_checks"] for p in (prior/"replay").glob("*/done.json"))
    check(checks==222390, f"incomplete historical checks: {checks}")
    return prior


def prepare(args, spec):
    prior = verify_prior(args.data,spec)
    path = args.out
    check(not path.resolve().is_relative_to(prior.resolve()), "do not write into original run")
    path.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(prior/"replay/done.json",path/"prior-replay.json")
    for seed in SEEDS:
        for arm in ARMS:
            get_model(args,arm,seed,"cpu")
    manifest = read(D01/"manifest.json")
    for name in ("paired-hard.csv","paired-soft.csv",*(f"seed-{s}/done.json" for s in SEEDS),
                 *(f"seed-{s}/D/follow-rollout.csv" for s in SEEDS)):
        check(sha(D01/name) == manifest[name], f"D archive changed {name}")
    for split in SPLITS:
        data = graphs(args,split)
        write_csv(path/(split+"-index.csv"), [dict(graph=e.seed,H=e.depth,b=e.base,n=len(e.neighbors),
                    source=e.source) for e in data],[])
    write(path/"spec.json",spec)
    print("PASS: 35 E10 checkpoints, 3 payloads, 105 archived H+50 cases, 222390 counts")


def pilot(args, spec_id):
    path = args.out/"pilot"
    path.mkdir()
    torch.cuda.reset_peak_memory_stats()
    model = get_model(args,"C",42,"cuda")
    data = graphs(args,"depth20")[:32]
    result = calculate(path, model, data,"depth20","C",42,"cuda",EXTRA,probe_count=32)
    # Size estimate is deliberately conservative. No claim of a calibrated ETA.
    result.update(peak_gpu=torch.cuda.max_memory_allocated(),seconds_at_pilot_rate=result["duration"]*16*105,
                  bytes_at_pilot_rate=result["bytes"]*16*105, free_bytes=shutil.disk_usage(path).free)
    write(path/"done.json",dict(spec=spec_id,files=inventory(path),**result))
    print("H+100 pilot only, prior H+50 gate verified",result,flush=True)


def execute(args, spec_id):
    pilot_info = verify(args.out/"pilot",spec_id)
    check(shutil.disk_usage(args.out).free >= 2*pilot_info["bytes_at_pilot_rate"],
          "insufficient space for conservative estimate, stop and report")
    root = args.out/"cases"
    root.mkdir(exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            model = get_model(args,arm,seed,"cuda")
            for split in SPLITS:
                key = f"{arm}-{seed}-{split}"
                path = root/key
                if path.exists():
                    info = verify(path,spec_id)
                    check((info["seed"],info["arm"],info["split"]) == (seed,arm,split), key)
                    continue
                path.mkdir()
                examples = graphs(args,split)
                expected = historical(arm,seed,split)
                result = calculate(path,model,examples,split,arm,seed,"cuda",EXTRA,reference=expected)
                write(path/"done.json",dict(spec=spec_id,files=inventory(path),**result))
    if not (root/"done.json").exists():
        write(root/"done.json",dict(spec=spec_id,files=inventory(root),cases=105))
    verify_gate(root,spec_id)
    print("PASS",root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check","pilot","run","report"))
    parser.add_argument("--data", type=Path, default=PLAN.parent/"tmp")
    parser.add_argument("--d-root", type=Path, default=PLAN.parent/"tmp/plan014-s2-d01")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    check(torch.cuda.is_available(), "remote CUDA required")
    spec = specification(args)
    if args.action == "check":
        prepare(args,spec)
        return
    check(read(args.out/"spec.json")==spec,"code, device, cache or checkpoint identity changed")
    verify_prior(args.data,spec)
    check(sha(args.out/"prior-replay.json")==PRIOR_GATE, "copied receipt changed")
    spec_id = sha(args.out/"spec.json")
    if args.action == "pilot":
        pilot(args,spec_id)
    elif args.action == "run":
        execute(args,spec_id)
    else:
        from frozen_long_report import deliver
        verify(args.out/"pilot",spec_id)
        verify_gate(args.out/"cases",spec_id)
        deliver(args.out, spec_id)


if __name__ == "__main__":
    main()
