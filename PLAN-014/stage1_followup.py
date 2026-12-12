"""PLAN-014 follow-up. Reproduce six frozen cases before the four TF-only controls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch

from stage1_codebook_eval import loader, write_csv
from stage1_data import CachedGraphs, WIDE_CACHE
from stage1_frozen import (CASES, PLAN, PROBES, REFERENCE, SPLITS, load_data, load_model,
                           paired_translation, read_probe, run_hidden, run_injections, write)
from stage1_frozen_report import read
from stage1_model import ModelConfig
from stage1_train import eligible_checkpoint, fit, teacher_probability

HIST = PLAN / "results-frozen-s1/evaluation"
ROOT = PLAN.parent / "tmp/plan014-followup"
OLD_RUNS = PLAN.parent / "tmp/plan014-wide-full"
CONTROLS = [(cell, seed) for cell, seed in CASES if cell in ("A-cls", "C-cls")]
LONG = (*PROBES, "sparse")
PROTOCOL = "plan014-followup-v1"


def digest(path):
    with path.open("rb") as data:
        checksum = hashlib.sha256()
        for part in iter(lambda: data.read(1024 * 1024), b""):
            checksum.update(part)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def historical_hashes():
    hashes = {(r["cell"], int(r["seed"])): r["sha256"] for r in read(HIST / "checkpoints.csv")
              if r["epoch"] == "10"}
    if set(hashes) != set(CASES):
        raise ValueError("incomplete historical checkpoint list")
    return hashes


def verify_rollout(rows, cell, seed, baseline):
    """Compare only identical windows. sparse H+1..50 has no historical reference."""
    keys = ("valid_nodes", "distance_nodes", "fr_hits", "tf_hits", "fr_joint_hits", "tf_joint_hits",
            "fr_pred_hits", "tf_pred_hits", "fr_false_reach", "fr_false_unreach",
            "tf_false_reach", "tf_false_unreach")

    def index(values):
        result = {}
        for row in values:
            if row["bucket"] != "all":
                continue
            key = (row["split"], row["axis"], row["index"])
            if key in result:
                raise ValueError(f"duplicate rollout row {key}")
            result[key] = tuple(int(row[k]) for k in keys)
        return result

    # New model seeds share the same cached graph IDs. For these runs only
    # compare node counts and window coverage against the archived data.
    reference_seed = seed if baseline or (cell, seed) in CASES else 42
    expected = index(r for r in read(HIST / "rollout.csv")
                     if r["cell"] == cell and int(r["seed"]) == reference_seed)
    actual = index(rows)
    extension = {("sparse", "extra", str(i)) for i in range(1, 51)}
    if set(actual) != set(expected) | extension:
        raise ValueError(f"{cell}/{seed}: rollout coverage mismatch")
    for key, old in expected.items():
        if actual[key][:len(keys) if baseline else 2] != old[:len(keys) if baseline else 2]:
            raise ValueError(f"{cell}/{seed} replay mismatch {key}: {actual[key]} vs {old}")
    for split in LONG:
        for i in range(1, 51):
            if actual[split, "extra", str(i)][:2] != actual[split, "terminal", "H"][:2]:
                raise ValueError(f"{split} H+{i}: invalid denominator")


def artifacts(case):
    return {p.relative_to(case).as_posix(): digest(p) for p in sorted(case.rglob("*"))
            if p.is_file() and p.name != "done.json"}


def check_case(case, cell, seed, baseline):
    meta = read_json(case / "done.json")
    ck = meta["checkpoint"]
    if (meta["protocol"], meta["baseline"], ck["cell"], ck["seed"], ck["file"], ck["epoch"]) != (
            PROTOCOL, baseline, cell, seed, "last.pt", 10):
        raise ValueError(f"{case}: invalid case identity")
    if baseline and ck["sha256"] != historical_hashes()[cell, seed]:
        raise ValueError(f"{case}: wrong historical weights")
    required = {"recovery.md", "hidden.md", "injection.md", "follow-rollout.csv", "recovery-episodes.csv",
                "recovery-summary.csv", "injection-cases.csv", "injection-rounds.csv", "injection-summary.csv",
                "hidden-delay.csv"}
    if cell == "C-cls":
        required.update(("hidden-dynamics.csv", "hidden-swap.csv", "hidden-single-swap.csv"))
    if not baseline:
        required.add("test-shift.csv")
        for split in PROBES:
            required.add(f"{split}/injection-cases.csv")
        if cell == "C-cls":
            required.update(("hidden-ablation.csv", "hidden-decoding.csv"))
            for split in ("val_id", *PROBES):
                required.update((f"{split}/read-probe.csv", f"{split}/entropy.csv"))
    files = artifacts(case)
    if files != meta["files"] or not required <= files.keys():
        raise ValueError(f"{case}: missing or modified results {required - files.keys()}")
    for name in required:
        if not (case / name).stat().st_size:
            raise ValueError(f"{case}: empty file {name}")
    verify_rollout(read(case / "follow-rollout.csv"), cell, seed, baseline)
    check_probes(case, cell, seed, baseline)
    return meta


def check_probes(case, cell, seed, baseline):
    from stage1_follow_inject import match_history
    cases = read(case / "injection-cases.csv")
    if baseline:
        count = 976 if cell == "C-cls" else 488
        if match_history(cases, f"{cell}-s{seed}") != (count, 0):
            raise ValueError("historical ±5 replay failed")
    for split, expected in (("test_id", 74), ("depth20", 170)):
        sites = {}
        for row in cases:
            if row["split"] == split and row["mode"] == "fields":
                key = (row["graph_seed"], row["node"])
                sites.setdefault(key, []).append(int(row["delta"]))
        if len(sites) != expected or any(sorted(v) != [-5, -2, -1, 1, 2, 5] for v in sites.values()):
            raise ValueError(f"{split}: incomplete matched sites")
    delays = read(case / "hidden-delay.csv")
    expected = {(s, str(d), f"H+{i}") for s in PROBES for d in (4, 8) for i in range(51)}
    if not expected <= {(r["split"], r["delay"], r["round"]) for r in delays}:
        raise ValueError("missing delayed-activation controls")
    if cell != "C-cls" and any(int(r["logit_changes"]) for r in delays):
        raise ValueError("negative control changed logits")
    if cell == "C-cls":
        for name in ("hidden-swap", "hidden-single-swap"):
            if len(read(case / f"{name}.csv")) != 16:
                raise ValueError(f"incomplete {name}")
    for r in read(case / "recovery-summary.csv"):
        if int(r["recovered"]) != sum(int(r[k]) for k in ("truth_only", "model_only", "both_changed")):
            raise ValueError("unclassified recovery")


def gate_manifest(root):
    cases = {}
    for cell, seed in CASES:
        case = root / "frozen" / f"{cell}-s{seed}"
        check_case(case, cell, seed, True)
        cases[case.name] = digest(case / "done.json")
    return dict(protocol=PROTOCOL, passed=True, cases=cases, cache_audit=digest(REFERENCE),
                training_code=digest(PLAN / "stage1_train.py"), model_code=digest(PLAN / "stage1_model.py"))


def require_pass(root):
    receipt = read_json(root / "frozen-pass.json")
    if receipt != gate_manifest(root):
        raise ValueError("frozen gate changed, do not train")


@torch.inference_mode()
def evaluate_case(model, data, device, out, cell, seed, baseline, *, record=None, include_mean=False):
    from stage1_follow_rollout import run_rollout_follow
    from stage1_follow_inject import run_inject_follow, verify_original
    from stage1_follow_hidden import run_hidden_follow

    batch = 32
    run_rollout_follow(model, data, device, batch, out, record=record)
    verify_rollout(read(out / "follow-rollout.csv"), cell, seed, baseline)
    run_inject_follow(model, data, device, batch, out)
    if baseline:
        verify_original(out, cell, seed)
    run_hidden_follow(model, data, device, batch, out)
    if baseline:
        return
    # Repeat the original E10 probes as well as the paired follow-up on TF-only.
    for split in ("val_id", *PROBES):
        target = out / split
        target.mkdir(exist_ok=True)
        if split in PROBES:
            run_injections(model, data[split], device, batch, target)
        if cell in ("C0-cls", "C-cls"):
            read_probe(model, data[split], device, batch, target)
    if cell == "C-cls":
        run_hidden(model, data["val_id"], data["test_id"], data["depth20"], device, batch, out,
                   include_mean=include_mean)
    pairs = zip(loader(data["test_id"], batch, None), loader(data["shift"], batch, None), strict=True)
    write_csv(out / "test-shift.csv", paired_translation(model, pairs, device), [])


def evaluate(args, reference, selected, baseline):
    runs = args.runs if baseline else args.root / "tf-runs"
    dest = args.root / ("frozen" if baseline else "tf-eval")
    dest.mkdir(parents=True, exist_ok=True)
    data = load_data(args.cache, reference)
    for cell, seed in selected:
        case = dest / f"{cell}-s{seed}"
        run = runs / cell / f"seed-{seed}"
        path = run / "last.pt"
        if not baseline:
            audit_training(run, cell, seed, reference)
        if case.exists():
            if check_case(case, cell, seed, baseline)["checkpoint"]["sha256"] != digest(path):
                raise ValueError(f"{case}: weights have changed")
            print(f"Verified existing {case}", flush=True)
            continue
        print(f"Evaluating {case}", flush=True)
        model, ck = load_model(path, cell, seed, reference, args.device, epoch=10,
                               expected_sha=historical_hashes()[cell, seed] if baseline else None,
                               tf_only=not baseline)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp) / case.name
            stage.mkdir()
            evaluate_case(model, data, args.device, stage, cell, seed, baseline)
            if not baseline:
                final = audit_steps(run)[-1]
                end, = (r for r in read(stage / "follow-rollout.csv")
                        if r["axis"] == "terminal" and r["split"] == "val_id" and r["bucket"] == "all")
                for prefix, key in (("fr", "val_id"), ("tf", "val_id_tf")):
                    if (int(end["distance_nodes"]), int(end[prefix + "_hits"])) != (
                            final[key]["eligible"], final[key]["correct"]):
                        raise ValueError(f"{case}: {prefix} validation replay mismatch")
            write(stage / "done.json", dict(protocol=PROTOCOL, baseline=baseline, checkpoint=ck,
                                           device=args.device, torch_version=str(torch.__version__),
                                           files=artifacts(stage)))
            check_case(stage, cell, seed, baseline)
            stage.rename(case)
        del model


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def audit_steps(run, *, tf_only=True, last_only=False):
    epochs = list(jsonl(run / "training.jsonl"))
    if len(epochs) != 10:
        raise ValueError(f"{run}: missing epochs")
    steps = list(jsonl(run / "steps.jsonl"))
    if len(steps) != 6250:
        raise ValueError(f"{run}: missing steps")
    for index, row in enumerate(steps, 1):
        probability = 1. if tf_only else teacher_probability(index, 1563)
        count, total = row["teacher_graph_rounds"], row["graph_rounds"]
        if (row["step"] != index or row["epoch"] != (index-1)//625+1 or row["batch"] != (index-1)%625+1
                or row["teacher_probability"] != probability or total <= 0 or not 0 <= count <= total
                or (probability in (0, 1) and count != probability * total)
                or row["clip_limit"] != 1 or row["clipped"] != (row["preclip_norm"] > 1)
                or not all(math.isfinite(row[k]) for k in ("loss", "preclip_norm", "lr"))):
            raise ValueError(f"{run}: bad update {index}")
    for e, epoch in enumerate(epochs, 1):
        part = steps[(e-1)*625:e*625]
        eligible = not last_only and eligible_checkpoint(e * 625, 1563, tf_only=tf_only)
        if (epoch["epoch"] != e or epoch["selection_eligible"] != eligible
                or (not eligible and epoch["best_updated"])
                or (tf_only and epoch["val_id"]["eligible"] != epoch["val_id_tf"]["eligible"])
                or epoch["max_preclip_norm"] != max(r["preclip_norm"] for r in part)
                or epoch["clipped_steps"] != sum(r["clipped"] for r in part)
                or not math.isclose(epoch["train_loss"], sum(r["loss"] for r in part) / 625)):
            raise ValueError(f"{run}: bad epoch {e}")
    return epochs


def audit_training(run, cell, seed, reference):
    epochs = audit_steps(run)
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    states = ck["optimizer"]["state"]
    if (not states or not ck["optimizer"]["param_groups"] or ck["epoch"] != 10
            or ck["scheduler"]["last_epoch"] != 6250 or not ck["model"]
            or ck["val_id"] != epochs[-1]["val_id"] or ck["seed"] != seed
            or ck["config"]["arm"] != cell.split("-")[0] or not ck.get("tf_only")
            or ck["split_payload_sha256"] != {s: reference[s]["payload_sha256"] for s in ("train", "val_id")}
            or any(not {"exp_avg", "exp_avg_sq", "step"} <= s.keys() or int(s["step"]) != 6250
                   for s in states.values())):
        raise ValueError(f"{run}: bad E10 checkpoint")


def train_controls(args, reference, selected):
    # No test data loaded here. The receipt covers pre-existing frozen files only.
    for name, size in (("train", 20000), ("val_id", 1000)):
        ds = CachedGraphs(args.cache, name, wide=True)
        if len(ds) != size or ds.meta["payload_sha256"] != reference[name]["payload_sha256"]:
            raise ValueError(f"unexpected {name} cache")
    for cell, seed in selected:
        run = args.root / "tf-runs" / cell / f"seed-{seed}"
        cfg = ModelConfig(arm=cell.split("-")[0], layers_per_round=2, distance_head_type="classification",
                          dist_enc="scalar_fourier", feedback_grad="detach", num_distance_classes=144)
        if not (run / "last.pt").exists():
            print(f"TF-only {cell} seed={seed} -> {run}", flush=True)
            fit(args.cache, run, cfg, seed, 10, 32, .001, args.device, tf_only=True)
        audit_training(run, cell, seed, reference)
        print(f"Checked 6250 TF-only updates and E10 checkpoint in {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "gate", "train", "evaluate", "report"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=WIDE_CACHE)
    parser.add_argument("--runs", type=Path, default=OLD_RUNS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cell", choices=["A-cls", "C0-cls", "C-cls"])
    parser.add_argument("--seed", type=int, choices=(42, 1234))
    args = parser.parse_args()
    if args.action in ("gate", "report") and (args.cell or args.seed):
        parser.error("gate/report always require all cases")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ref = read_json(REFERENCE)["splits"]
    selected = [(c, s) for c, s in (CASES if args.action == "freeze" else CONTROLS)
                if (not args.cell or c == args.cell) and (not args.seed or s == args.seed)]
    if not selected:
        parser.error("only frozen baselines include C0")
    if args.action == "freeze":
        evaluate(args, ref, selected, True)
    elif args.action == "gate":
        receipt = gate_manifest(args.root)
        from stage1_follow_report import publish
        publish(args.root, baseline=True)
        write(args.root / "frozen-pass.json", receipt)
        print("PASS: verified six E10 cases, historical replay and paired probes", flush=True)
    else:
        require_pass(args.root)
        if args.action == "train":
            train_controls(args, ref, selected)
        elif args.action == "evaluate":
            evaluate(args, ref, selected, False)
        else:
            from stage1_follow_report import publish
            publish(args.root, baseline=False)


if __name__ == "__main__":
    main()
