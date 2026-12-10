"""Run one extra-seed job: train if needed, verify, then val_id diagnostics."""
import argparse
from pathlib import Path
import subprocess, sys

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
CLEAN = {"A-cls": ("A", "classification", 1.0), "C0-cls": ("C0", "classification", 1.0),
         "C-cls": ("C", "classification", 1.0), "A-reg": ("A", "regression", 100.0),
         "C-reg": ("C", "regression", 100.0)}
TF = {"A-cls": "A", "C-cls": "C"}


def ok(run, seed, arm, head, tf_only):
    last = run / "last.pt"
    if not last.is_file():
        return False
    import torch
    ck = torch.load(last, map_location="cpu", weights_only=True)
    states = ck["optimizer"]["state"]
    good = (ck["epoch"] == 10 and ck["seed"] == seed and ck["config"]["arm"] == arm
            and ck["config"]["distance_head_type"] == head and ck["scheduler"]["last_epoch"] == 6250
            and bool(ck["model"]) and bool(ck["optimizer"]["param_groups"]) and bool(states)
            and all({"exp_avg", "exp_avg_sq", "step"} <= s.keys() for s in states.values()))
    return good and (bool(ck.get("tf_only")) if tf_only else True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("clean", "tf"), required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cache", type=Path, default=PLAN / "tmp/plan014-stage1-wide-cache")
    ap.add_argument("--clean-runs", type=Path, default=PLAN / "tmp/plan014-wide-full")
    ap.add_argument("--tf-runs", type=Path, default=PLAN / "tmp/plan014-extra-tf")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from stage1_model import ModelConfig
    from stage1_train import fit
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if a.kind == "clean":
        arm, head, scale = CLEAN[a.cell]
        run = a.clean_runs / a.cell / f"seed-{a.seed}"
        if not ok(run, a.seed, arm, head, False):
            if (run / "last.pt").exists() or (run / "training.jsonl").exists():
                print(f"SKIP dirty {a.cell}-s{a.seed}: {run}", flush=True)
                return 3
            cfg = ModelConfig(arm=arm, layers_per_round=2, distance_head_type=head,
                              dist_enc="scalar_fourier", feedback_grad="detach",
                              num_distance_classes=144, readout_scale=scale)
            print(f"train clean {a.cell}-s{a.seed}", flush=True)
            fit(a.cache, run, cfg, a.seed, 10, 32, .001, a.device, teacher_forcing_steps=1563)
            if not ok(run, a.seed, arm, head, False):
                print(f"FAIL checkpoint {a.cell}-s{a.seed}", flush=True)
                return 4
        checkpoint = run / "best_id.pt"
    else:
        arm = TF[a.cell]
        run = a.tf_runs / a.cell / f"seed-{a.seed}"
        if not ok(run, a.seed, arm, "classification", True):
            if (run / "last.pt").exists() or (run / "training.jsonl").exists():
                print(f"SKIP dirty {a.cell}-s{a.seed}: {run}", flush=True)
                return 3
            cfg = ModelConfig(arm=arm, layers_per_round=2, distance_head_type="classification",
                              dist_enc="scalar_fourier", feedback_grad="detach",
                              num_distance_classes=144, readout_scale=1.0)
            print(f"train tf {a.cell}-s{a.seed}", flush=True)
            fit(a.cache, run, cfg, a.seed, 10, 32, .001, a.device, tf_only=True)
            if not ok(run, a.seed, arm, "classification", True) or len((run / "steps.jsonl").read_text().splitlines()) != 6250:
                print(f"FAIL checkpoint {a.cell}-s{a.seed}", flush=True)
                return 4
        checkpoint = run / "last.pt"
    diag = run / "val-diagnostics"
    if not diag.exists():
        command = [sys.executable, "-B", str(HERE / "stage1_codebook_eval.py"),
                   "--checkpoint", str(checkpoint), "--cache", str(a.cache),
                   "--out", str(diag), "--batch-size", "32", "--device", "cuda"]
        if subprocess.run(command).returncode != 0:
            print(f"FAIL diagnostics {a.cell}-s{a.seed}", flush=True)
            return 5
    print(f"done {a.kind} {a.cell}-s{a.seed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
