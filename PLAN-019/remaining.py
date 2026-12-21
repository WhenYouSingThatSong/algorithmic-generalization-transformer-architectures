"""PLAN-019. No default launch, one explicitly named run per invocation."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

import first_six as base
import protocol as p

HERE = Path(__file__).resolve().parent


def sources():
    result = base.source_hashes()
    for path in [Path(__file__), HERE/"protocol.py",
                 base.OLD/"author_c/prepare.py", base.OLD/"beyond_tasks/__init__.py",
                 base.OLD/"beyond_tasks/author_sources.py",
                 base.OLD/"beyond_tasks/polynomial/__init__.py",
                 base.OLD/"beyond_tasks/kg/__init__.py"]:
        result[path.relative_to(HERE.parent).as_posix()] = hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return result


SOURCES = sources()


def save(path, spec, step, model, opt):
    if sources() != SOURCES:
        raise RuntimeError("Training source changed during execution")
    tmp = path.with_suffix(".part")
    torch.save(dict(spec=spec, step=step, sources=SOURCES, model=model.state_dict(),
                    optimizer=opt.state_dict(), torch_version=str(torch.__version__)), tmp)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(base.digest(path), encoding="ascii")


def restore(path, case, device, *, resume=False):
    if case in base.CASES:
        if resume:
            raise ValueError("First six are read-only")
        return base.restore(path, case, device)
    if base.digest(path) != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Checkpoint hash mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = p.full_spec(case)
    step = data["step"]
    if data["spec"] != spec or step not in base.SAVES or data["sources"] != SOURCES:
        raise ValueError("Configuration, step or training sources differ")
    model = p.create(spec, device)
    model.load_state_dict(data["model"])
    if not resume:
        return model.eval().requires_grad_(False), step
    if step >= base.STEPS:
        raise ValueError("Final checkpoint cannot resume")
    opt = base.optimizer_for(model)
    opt.load_state_dict(data["optimizer"])
    if any(int(opt.state[param]["step"]) != step for param in model.parameters()):
        raise ValueError("AdamW history does not match the checkpoint")
    return model, opt, step


def compute(model, spec, step):
    batch, budget = p.draw(spec, step)
    k = p.holding(spec, step)
    edit = p.plan_edit(spec, step, batch, budget)
    pred, post, norms = p.rollout(model, batch, budget, k, edit, spec["noise"])
    y = batch.answers.to(pred.device)
    loss, terminal, later = p.objective(pred, post, y, spec["hold_weight"])
    n = batch.lengths
    t = n if budget is None else torch.full_like(n, budget)
    row = dict(step=step, cap=p.cap_at(spec, step), budget=budget, k=k,
               count=len(n), length_counts=n.bincount().tolist(),
               lt=int((t<n).sum()), eq=int((t==n).sum()), gt=int((t>n).sum()),
               useful_rounds=int(t.sum())+k*len(n), executed_rounds=int(t.max()+k)*len(n),
               supervised=len(n)*(1+k), donor_rounds=0, edits=[])
    if edit is not None:
        row["donor_rounds"] = len(edit.rows)*int(edit.rounds.max())
        distances = norms.cpu()
        for i, j in enumerate(edit.rows.tolist()):
            sites = edit.sites[i].nonzero().flatten().tolist()
            d, r, length, end = int(edit.changed[i]), int(edit.rounds[i]), int(n[j]), int(t[j])
            row["edits"].append(dict(row=j, n=length, t=end, r=r, remaining=end-r,
                                      changed=d, candidates=length-d, sites=sites,
                                      original=int(batch.tokens[j,d]), replacement=int(edit.tokens[i,d]),
                                      eq=length in sites, delta=distances[i, sites].tolist()))
    row.update(injected=len(row["edits"]), correct=int((pred.detach().argmax(-1)==y).sum()),
               loss=float(loss.detach()), loss_terminal=float(terminal),
               loss_hold=None if later is None else float(later),
               hold_correct=None if not k else int((post.detach().argmax(-1)==y[:,None]).sum()))
    if not math.isfinite(row["loss"]):
        raise FloatingPointError(step)
    return loss, row


def train(case, out, device, resume=None):
    if case not in p.REMAINING:
        raise ValueError("Only the remaining 39 runs are supported")
    spec = p.full_spec(case)
    if resume:
        model, opt, start = restore(resume, case, device, resume=True)
    else:
        model = p.create(spec, device)
        opt, start = base.optimizer_for(model), 0
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out/"config.json",dict(spec=spec, start=start, sources=SOURCES,
                    device=str(device), torch=str(torch.__version__),
                    parent=base.digest(resume) if resume else None))
    model.train()
    begin = time.monotonic()
    with (out/"steps.jsonl").open("x", encoding="utf8") as log:
        for step in range(start+1, base.STEPS+1):
            opt.param_groups[0]["lr"] = base.lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss, row = compute(model, spec, step)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"],
                                                        error_if_nonfinite=True))
            opt.step()
            row.update(lr=base.lr_at(step), grad_preclip=grad, clipped=grad>spec["grad_clip"],
                       elapsed_s=time.monotonic()-begin,
                       peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)
            log.write(json.dumps(row, allow_nan=False, separators=(",",":"))+"\n")
            if step % 100 == 0:
                log.flush()
            if step in base.SAVES:
                save(out/f"step-{step}.pt", spec, step, model, opt)
                print(case, step, row["loss"], grad, flush=True)
    base.write_json(out/"done.json",dict(case=case, updates=base.STEPS,
                                      final=base.digest(out/f"step-{base.STEPS}.pt")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plan")
    run = actions.add_parser("train")
    run.add_argument("--case", choices=p.REMAINING, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps([p.recipe(c) for c in p.REMAINING], indent=2))
    else:
        train(args.case, args.out, torch.device(args.device), args.resume)


if __name__ == "__main__":
    main()
