"""PLAN-019. Only the six clean FSC runs. No command defaults to training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "PLAN-012"
sys.path.insert(0, str(OLD))
from beyond_tasks.fsc import build
from beyond_tasks.model import BeyondLoop, ModelConfig

CASES = ("F1-17", "F1-18", "F1-19", "F3-17", "F5-17", "F7-17")
SAVES = (10000, 20000, 30000, 50000, 75000, 100000)
STEPS = SAVES[-1]
BATCH = 64
WORLD = build(16, 8, 1.0, seed=42)
CONFIG = ModelConfig()
VERSION = "plan019-fsc-once-v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recipe(case):
    if case not in CASES:
        raise ValueError(case)
    group, seed = case.split("-")
    cap = 12 if group in ("F1", "F3") else 24
    lam = (cap // 2 + 1) if group in ("F3", "F7") else None
    return dict(case=case, seed=int(seed), cap=cap, poisson=lam, clip=[2, cap+2] if lam else None,
                world_seed=42, transitions=WORLD.transitions.tolist(), version=VERSION,
                updates=STEPS, batch=BATCH, arch=vars(CONFIG), input_once=True,
                zero_residual_projections=True, hold=False, inject=False,
                lr=1e-4, constant_steps=10000, wd=0.01, grad_clip=1.0)


def source_hashes():
    return {p.relative_to(HERE.parent).as_posix():
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in (
        Path(__file__).resolve(), OLD/"beyond_tasks/model.py",
        OLD/"beyond_tasks/tasks.py", OLD/"beyond_tasks/fsc/__init__.py")}


SOURCES = source_hashes()


def cap_at(step, cap):
    return min(cap, 3 + (step-1)//1000)


def lr_at(step):
    if not 1 <= step <= STEPS:
        raise ValueError(step)
    return 1e-4 * (1 + math.cos(math.pi * max(0, step-10000)/90000)) / 2


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def draw(spec, step):
    # Stateless random streams: replaying an update never consumes the data stream.
    key = spec["seed"] * 1_000_000 + step
    rng = generator(key)
    lengths = torch.randint(2, cap_at(step, spec["cap"])+1, (BATCH,), generator=rng)
    batch = WORLD.sample(lengths, rng)
    if spec["poisson"] is None:
        return batch, None
    t = torch.poisson(torch.tensor(float(spec["poisson"])), generator=generator(key+100_000_000))
    return batch, int(t.clamp(*spec["clip"]))


class SingleInput(BeyondLoop):
    """Reuse MR submodules only. Right padding comes strictly after each EQ."""
    def __init__(self, cfg=CONFIG):
        if cfg.mode != "mr":
            raise ValueError("Independent EQ head required")
        super().__init__(WORLD.symbols, cfg)
        for block in self.blocks:
            for layer in (block.proj, block.mlp[-1]):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

    def start(self, tokens, lengths):
        seq = F.pad(tokens, (0, 1), value=self.pad)
        seq.scatter_(1, lengths[:, None], self.eq)
        return self.embedding(seq)

    def advance(self, h):
        for block in self.blocks:
            h = block(h, None)  # is_causal=True, no path from padding to EQ
        return self.final_norm(h)

    def forward(self, tokens, lengths, budget=None):
        h = self.start(tokens, lengths)
        rounds = tokens.size(1) if budget is None else budget
        for r in range(rounds):
            new = self.advance(h)
            h = new if budget is not None else torch.where((lengths > r)[:, None, None], new, h)
        return self.readout(h[torch.arange(len(h), device=h.device), lengths])


def create(case, device):
    torch.manual_seed(recipe(case)["seed"])
    return SingleInput().to(device)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)


def save(path, case, step, model, optimizer):
    if SOURCES != source_hashes():
        raise RuntimeError("Training source changed during the run")
    tmp = path.with_suffix(".part")
    torch.save(dict(spec=recipe(case), step=step, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), sources=SOURCES,
                    torch_version=str(torch.__version__)), tmp)
    os.replace(tmp, path)
    path.with_suffix(".sha256").write_text(digest(path), encoding="ascii")


def restore(path, case, device, *, resume=False):
    if digest(path) != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Checkpoint checksum mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["spec"] != recipe(case) or data["step"] not in SAVES:
        raise ValueError("Checkpoint case, world, or step mismatch")
    if data["sources"] != SOURCES:
        raise ValueError("Training source changed since checkpoint")
    model = create(case, device)
    model.load_state_dict(data["model"])
    if not resume:
        return model.eval().requires_grad_(False), data["step"]
    opt = optimizer_for(model)
    opt.load_state_dict(data["optimizer"])
    if data["step"] == STEPS or any(int(opt.state[p]["step"]) != data["step"] for p in model.parameters()):
        raise ValueError("Not a resumable intermediate checkpoint")
    return model, data["step"], opt


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train(case, out, device, resume):
    spec = recipe(case)
    if resume:
        model, start, opt = restore(resume, case, device, resume=True)
    else:
        model = create(case, device)
        start, opt = 0, optimizer_for(model)
    out.mkdir(exist_ok=False, parents=True)
    write_json(out/"config.json", dict(spec=spec, sources=source_hashes(), device=str(device),
               parent=digest(resume) if resume else None, start=start, torch=str(torch.__version__)))
    begin = time.monotonic()
    model.train()
    with (out/"steps.jsonl").open("x", encoding="utf-8") as log:
        for step in range(start+1, STEPS+1):
            batch, budget = draw(spec, step)
            n = batch.lengths
            lr = lr_at(step)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            logits = model(batch.tokens.to(device), n.to(device), budget)
            answers = batch.answers.to(device)
            loss = F.cross_entropy(logits, answers)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(step)
            opt.step()
            t = n if budget is None else torch.full_like(n, budget)
            row = dict(step=step, cap=cap_at(step, spec["cap"]), lr=lr,
                       loss=loss_value, grad_preclip=norm.item(), clipped=norm.item()>1,
                       correct=int((logits.detach().argmax(1)==answers).sum()), count=len(n),
                       budget=budget, length_counts=n.bincount().tolist(),
                       lt=int((t<n).sum()), eq=int((t==n).sum()), gt=int((t>n).sum()),
                       useful_rounds=int(t.sum()), executed_rounds=int(t.max())*len(n),
                       elapsed_s=time.monotonic()-begin,
                       peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            if step % 100 == 0:
                log.flush()
            if step in SAVES:
                save(out/f"step-{step}.pt", case, step, model, opt)
                print(case, step, row, flush=True)
    write_json(out/"done.json", dict(case=case, updates=STEPS, final=digest(out/f"step-{STEPS}.pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "train"])
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        for name in CASES:
            print(name, recipe(name)["cap"], recipe(name)["poisson"] or "T=n", SAVES)
    elif not args.out or not args.case:
        parser.error("train requires one --case and a fresh --out")
    else:
        train(args.case, args.out, torch.device(args.device), args.resume)
