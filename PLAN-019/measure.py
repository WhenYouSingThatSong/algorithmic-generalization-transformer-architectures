"""Read-only checkpoints. Development diagnostics and fresh length tests are separate."""
import argparse
from pathlib import Path

import numpy as np
import torch

import diagnostics
import first_six as base
import frozen
import protocol as p
from remaining import restore

LENGTHS = (4,6,8,10,12,16,20,24,28,32,40,48,64,80,96,128,160,192,256,384,512)
RECHECK_STREAM = 8191
RECHECK_COUNT = 1024


def recheck_lengths(cap):
    if cap not in (12, 24):
        raise ValueError(cap)
    return (*range(2,21,2), *range(24,4*cap+1,4))


@torch.no_grad()
def clean_lengths(model, spec, device, out, lengths, count, stream, chunk):
    """Same prompt sequence across cases. Chunking only changes forward batch size."""
    w = p.world(spec.get("task",p.FSC))
    curves, budgets = [], []
    for n in lengths:
        q = w.sample(torch.full((count,), n), base.generator(stream*10000+n))
        horizon = max(3*n, n+12, 36)
        pred, margins = [], []
        for i in range(0,count,chunk):
            sl = slice(i,i+chunk)
            h = model.start(q.tokens[sl].to(device), q.lengths[sl].to(device))
            y = q.answers[sl].to(device)
            steps = []
            for _ in range(horizon):
                h = model.advance(h)
                steps.append(model.readout(h[:,-1]))
            scores = torch.stack(steps)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(n)
            pred.append(scores.argmax(-1).cpu().numpy())
            ix = torch.arange(len(y),device=device)
            truth = scores[:,ix,y]
            scores[:,ix,y] = -torch.inf
            margins.append((truth-scores.amax(-1)).cpu().numpy())
        pred = np.concatenate(pred,axis=1)
        margin = np.concatenate(margins,axis=1)
        events = frozen.clean_curves(pred,q.answers.numpy())
        np.savez_compressed(out/f"clean-{n}.npz", tokens=q.tokens.numpy(), trace=q.trace.numpy(),
                            pred=pred, margin=margin)
        weights = frozen.budget_weights(spec,n)
        budgets.extend(frozen.expected(events["correct"].sum(1),weights,n,count))
        for t in range(horizon):
            curves.append(dict(n=n,t=t+1,count=count,margin=float(margin[t].mean()),
                               **{key:int(val[t].sum()) for key,val in events.items()}))
    frozen.table(out/"clean.csv",curves)
    frozen.table(out/"budgets.csv",budgets)


def evaluate(case, checkpoint, out, device, *, split, lengths=None, count=None, chunk=32):
    if split not in ("validation", "length-test", "length-recheck") or chunk < 1:
        raise ValueError(split)
    spec = base.recipe(case) if case in base.CASES else p.full_spec(case)
    model, step = restore(checkpoint,case,device)
    task = spec.get("task",p.FSC)
    if split == "validation":
        if lengths is not None or count is not None:
            raise ValueError("Validation sizes are fixed")
        ns = list(range(2,spec["cap"]+1))
        count,stream = 256,4190
    else:
        if step != base.STEPS:
            raise ValueError("Length tests require the final checkpoint")
        repeat = split == "length-recheck"
        allowed = recheck_lengths(spec["cap"]) if repeat else LENGTHS
        if not count or count<1 or not lengths or len(set(lengths))!=len(lengths) or not set(lengths)<=set(allowed):
            raise ValueError("Specify distinct test lengths and a positive count")
        if repeat and count != RECHECK_COUNT:
            raise ValueError("Recheck uses 1024 questions per length")
        ns,stream = list(lengths), RECHECK_STREAM if repeat else 8190
    paired = split=="validation" and task==p.FSC
    options = dict(clean_n=ns, clean_size=count)
    if paired:
        options.update(detail_n=[n for n in (6,12,20,24) if n<=spec["cap"]],
                       pairs=32,fit=512,test=256)
    out.mkdir(parents=True,exist_ok=False)
    base.write_json(out/"manifest.json",dict(spec=spec, step=step, options=options, split=split,
                    stream=stream, chunk=None if paired else chunk, checkpoint=base.digest(checkpoint),
                    frozen=base.digest(frozen.__file__), measure=base.digest(__file__),
                    diagnostics=base.digest(diagnostics.__file__)))
    if paired:
        frozen.evaluate(model,device,spec,out,**options)
    else:
        clean_lengths(model,spec,device,out,ns,count,stream,chunk)
    base.write_json(out/"done.json",{f.name:base.digest(f) for f in out.iterdir() if f.is_file()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["validation","length-test","length-recheck"])
    parser.add_argument("--case", choices=p.ALL, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lengths", nargs="+", type=int, choices=sorted(set(LENGTHS+recheck_lengths(24))))
    parser.add_argument("--count", type=int)
    parser.add_argument("--chunk", type=int, default=32)
    args = parser.parse_args()
    evaluate(args.case,args.checkpoint,args.out,torch.device(args.device),split=args.split,
             lengths=args.lengths,count=args.count,chunk=args.chunk)
