"""Check the paired prefix already present in training logs, without running a model."""
import csv
import json
import sys
from pathlib import Path

def prefix(root, seed):
    runs = [root / "runs" / f"{arm}-short-{seed}" for arm in "CD"]
    out = {"seed": seed}
    first = {}
    with (runs[0] / "steps.jsonl").open() as c, (runs[1] / "steps.jsonl").open() as d:
        for step, (u, v) in enumerate(zip(c, d, strict=True), 1):
            a, b = json.loads(u), json.loads(v)
            assert a["step"] == b["step"] == step
            if step > 1875:
                break
            for k in ("ids", "H", "slack", "teacher_probability", "teacher_graph_rounds", "lr"):
                assert a[k] == b[k]
            assert not a.get("transfers") and not b.get("transfers")
            for k in ("loss", "preclip_norm"):
                if k not in first and a[k] != b[k]:
                    first[k] = (step, abs(a[k] - b[k]))
        assert step == 1876
    for k in ("loss", "preclip_norm"):
        out[k+"_step"], out[k+"_abs_diff"] = first.get(k, ("", 0))
    for arm, run in zip("CD", runs):
        logs = [json.loads(line) for line in (run/"training.jsonl").read_text().splitlines()]
        assert len(logs) == 10
        for i, x in enumerate(logs, 1):
            r = x["val_id"]
            assert x["epoch"] == i and r["eligible"] == 22112
            out[arm+"_E"+str(i)] = r["eligible"] - r["correct"]
    return out

if __name__ == "__main__":
    rows = [prefix(Path(sys.argv[1]), s) for s in (42,1234,7,2024,2025,2026,7777)]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
