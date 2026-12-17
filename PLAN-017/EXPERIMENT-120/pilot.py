"""PLAN-017 experiment 120. Paired FSC short post-training from frozen PLAN-012 C."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

# Launch from repository root, even when the script is staged under tmp/.
sys.path.insert(0, str(Path.cwd() / "PLAN-012"))
from beyond_tasks import make_world
from beyond_tasks.model import BeyondLoop, ModelConfig

TASK = "fsc-s16-f8-a100"
HASHES = {
    17: "d33c8239fb44d478a279d3ce891f0eea3908a20f0087d07623d84fe1014292ef",
    18: "7a966cdbc0120a4979f3747ec8a7da9dbaea9c2a812502a03cb85845c065db18",
    19: "e40d84c0a9d4b30f058966e8ca7fba2707b5591024f6a1deff81710dcfce7bff",
}
LENGTHS = (12, 20, 24, 28, 32, 36, 48)
STEPS = 1000
BATCH = 64
N = 512
RATE = 1e-5
TRAIN = 17120000
EVAL = 17130000
WORLD = make_world(TASK, 42, "authors")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(seed, root):
    path = root / f"c{seed}" / TASK / "model.pt"
    if sha(path) != HASHES[seed]:
        raise ValueError(f"wrong C hash: {path}")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (record["task"] != TASK or record["summary"]["steps"] != 100000
            or record["settings"]["seed"] != seed or record["settings"]["training"] != "normal"
            or ModelConfig(**record["config"]) != ModelConfig()
            or not torch.equal(record["world"]["transitions"], WORLD.transitions)
            or not torch.equal(record["world"]["allowed"], WORLD.allowed)
            or record["world"]["operator_offset"] != WORLD.operator_offset):
        raise ValueError("incompatible checkpoint")
    model = BeyondLoop(WORLD.symbols, ModelConfig())
    model.load_state_dict(record["model"])
    return model


def window(model, inputs, lengths):
    # Indexed by the individual problem's n, not the mixed batch's longest n.
    _, states = model(inputs, lengths, rounds=inputs.size(1) + 4, return_eq=True)
    idx = lengths[:, None] - 1 + torch.arange(5, device=lengths.device)
    rows = torch.arange(len(lengths), device=lengths.device)[:, None]
    return model.readout(states[idx, rows])


def objective(logits, y, hold):
    ce = F.cross_entropy(logits.transpose(1, 2), y[:, None].expand(-1, 5), reduction="none")
    main = ce[:, 0].mean()
    tail = ce[:, 1:].mean()
    return (0.5 * (main + tail) if hold else main), main, tail


def train(model, seed, arm, out):
    rng = torch.Generator().manual_seed(TRAIN + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    model.train()
    digest = hashlib.sha256()
    with (out / f"{seed}-{arm}.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("step", "lr", "loss", "at_n", "after_n", "grad_before_clip"))
        for step in range(1, STEPS+1):
            lr = RATE * min(step / 50, 1.) * (1+math.cos(math.pi*max(0,step-50)/(STEPS-50)))/2
            opt.param_groups[0]["lr"] = lr
            batch = WORLD.sample(torch.randint(2, 13, (BATCH,), generator=rng), rng)
            for part in (batch.tokens, batch.lengths, batch.answers):
                digest.update(part.contiguous().numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            logits = window(model, batch.tokens.cuda(), batch.lengths.cuda())
            loss, main, tail = objective(logits, batch.answers.cuda(), arm == "hold")
            if not torch.isfinite(torch.stack([loss, main, tail])).all():
                raise ValueError("nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            writer.writerow((step, lr, loss.item(), main.item(), tail.item(), norm.item()))
            if step % 250 == 0:
                f.flush()
                print(seed, arm, step, round(main.item(),5), round(tail.item(),5), flush=True)
    file = out / f"{seed}-{arm}.pt"
    torch.save(dict(seed=seed, arm=arm, source=HASHES[seed], steps=STEPS, model=model.state_dict()), file)
    return digest.hexdigest(), sha(file)


@torch.no_grad()
def evaluate(model):
    model.eval()
    result = {}
    for n in LENGTHS:
        rng = torch.Generator().manual_seed(EVAL + n)
        records = []
        for _ in range(N // 32):
            batch = WORLD.sample(torch.full((32,), n), rng)
            pred = window(model, batch.tokens.cuda(), batch.lengths.cuda()).argmax(-1).cpu()
            records.extend(zip(batch.tokens.tolist(), batch.answers.tolist(), pred.tolist()))
        result[n] = records
    return result


def summarize(seed, scores, out, table):
    with gzip.open(out / f"{seed}-paired.jsonl.gz", "xt") as f:
        for n in LENGTHS:
            for i, group in enumerate(zip(*(scores[a][n] for a in scores), strict=True)):
                tokens, y, _ = group[0]
                if any(x != tokens or z != y for x,z,_ in group):
                    raise ValueError("query mismatch")
                f.write(json.dumps(dict(seed=seed, n=n, i=i, tokens=tokens, y=y,
                                        pred={a:r[2] for a,r in zip(scores,group)}))+"\n")
            bits = {a:torch.tensor([[v==y for v in pred] for _,y,pred in rows[n]]) for a,rows in scores.items()}
            for i in (0, 4):
                base, normal, hold = (bits[a][:, i] for a in ("initial", "normal", "hold"))
                table.writerow([seed,n,i,len(base),int(base.sum()),int(normal.sum()),int(hold.sum()),
                                int((hold & ~normal).sum()),int((normal & ~hold).sum())])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("tmp/runs/plan012-runs"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one reserved GPU")
    models = {s:load(s, args.root) for s in HASHES}
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    metadata = dict(source=HASHES, script=sha(Path(__file__)), torch=torch.__version__,
                    precision=torch.get_float32_matmul_precision(), device=torch.cuda.get_device_name(),
                    train=TRAIN, eval=EVAL, lengths=LENGTHS, steps=STEPS, batch=BATCH, max_lr=RATE, runs=[])
    with (args.out / "summary.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("seed,n,extra,count,initial,normal,hold,gained,lost".split(","))
        for seed, model in models.items():
            torch.manual_seed(seed)
            print("seed",seed, flush=True)
            scores = {"initial":evaluate(model.cuda())}
            model.cpu()
            trains = set()
            for arm in ("normal","hold"):
                start = time.monotonic()
                model = load(seed, args.root).cuda()
                digest, weights = train(model,seed,arm,args.out)
                trains.add(digest)
                scores[arm] = evaluate(model)
                metadata["runs"].append(dict(seed=seed, arm=arm, train_hash=digest, weights=weights,
                                             seconds=time.monotonic()-start))
                model.cpu()
            if len(trains) != 1:
                raise ValueError("training inputs differ")
            summarize(seed,scores,args.out,writer)
            f.flush()
            print("done", seed, time.monotonic()-started, flush=True)
    metadata.update(seconds=time.monotonic()-started, summary=sha(args.out/"summary.csv"))
    (args.out/"done.json").write_text(json.dumps(metadata,indent=2))


if __name__ == "__main__":
    main()
