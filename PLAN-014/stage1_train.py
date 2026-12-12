"""Fit PLAN-014 models. Training opens only train and val_id."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
from statistics import median

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from stage1_data import FORMAT, CachedGraphs, collate
from stage1_model import DISTANCE_BETA, DISTANCE_SCALE, ModelConfig, LoopModel, distance_decision, round_loss


def optimizer_for(model, lr, total_steps):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, math.ceil(0.05 * total_steps))

    def multiplier(index):
        if index < warmup:
            return (index + 1) / warmup
        progress = min(1.0, (index - warmup + 1) / max(1, total_steps - warmup))
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    return optimizer, scheduler


def teacher_probability(step, warmup_steps):
    """Linear decay over one-based updates; a one-update warmup uses full forcing."""
    if step < 1 or warmup_steps < 0:
        raise ValueError("step must be positive and warmup_steps nonnegative")
    if step > warmup_steps:
        return 0.
    if warmup_steps == 1:
        return 1.
    return (warmup_steps - step) / (warmup_steps - 1)


def train_update(model, batch, optimizer, scheduler, slack, *, teacher_prob=0., teacher_rng=None,
                 clip_history=None, diagnostics=None, before_clip=None, transfers=None):
    """Optionally replace paired explicit fields per graph/boundary; C's hidden state flows normally."""
    if not 0. <= teacher_prob <= 1. or (0. < teacher_prob < 1. and teacher_rng is None):
        raise ValueError("teacher_prob must be in [0,1]; fractional forcing needs a teacher_rng")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rounds = int(batch.depth.max()) + slack
    teacher_count = 0
    graphs = len(batch.depth)

    def inject_fields(t, distance, reach, hidden):
        nonlocal teacher_count
        truth_d, truth_r, _ = batch.target(t)
        truth_field = model.fields_from_distance(truth_d, truth_r).to(distance)
        if teacher_prob == 1.:
            teacher_count += graphs
            return truth_field, truth_r.to(reach.dtype), hidden
        draws = [teacher_rng.random() < teacher_prob for _ in range(graphs)]
        teacher_count += sum(draws)
        mask = torch.tensor(draws, device=reach.device)[:, None]
        field_mask = mask.view((graphs,) + (1,) * (distance.ndim - 1))
        return (torch.where(field_mask, truth_field, distance),
                torch.where(mask, truth_r.to(reach.dtype), reach), hidden)

    if transfers is not None and teacher_prob:
        raise ValueError("Teacher forcing and state transfer must not overlap")
    trace = model.rollout(batch.inputs, rounds, state_hook=inject_fields if teacher_prob else transfers)

    def losses():
        for t, out in enumerate(trace, start=1):
            if transfers is not None:
                transfers.observe(t, out)
            # The exact same unmodified round target and masks for C and D.
            yield round_loss(out, batch.inputs, batch.target(t))

    loss = sum(losses()) / rounds
    loss.backward()
    if before_clip is not None:
        before_clip(model, optimizer)
    clip_limit = max(1., 2 * median(clip_history)) if clip_history else 1.
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_limit, error_if_nonfinite=True))
    if clip_history is not None:
        clip_history.append(norm)
        del clip_history[:-100]
    if diagnostics is not None:
        if transfers is not None:
            diagnostics.update(transfers.diagnostics())
        diagnostics.update(teacher_probability=teacher_prob, teacher_graph_rounds=teacher_count,
                           graph_rounds=(rounds - 1) * graphs, clip_limit=clip_limit)
    optimizer.step()
    scheduler.step()
    return float(loss.detach()), norm


@torch.no_grad()
def terminal_counts(model, batch, *, forced=False):
    """Pool each graph exactly once at its own H. Reach is also assessed separately."""
    model.eval()
    x = batch.inputs
    counts = torch.zeros(8, device=x.valid.device, dtype=torch.float64)
    def fields(t, distance, reach, hidden):
        truth, arrived, _ = batch.target(t)
        return model.fields_from_distance(truth, arrived).to(distance), arrived.to(reach), hidden

    trace = model.rollout(x, int(batch.depth.max()), state_hook=fields) if forced else model.rollout(x, int(batch.depth.max()))
    for t, out in enumerate(trace, start=1):
        d, reachable, parents = batch.target(t)
        mask = x.valid & ~x.source & (batch.depth == t).unsqueeze(1)
        dist_mask = mask & reachable
        legal = parents.gather(-1, out.pred_prob.argmax(-1, keepdim=True)).squeeze(-1)
        error = F.smooth_l1_loss(out.distance, d, reduction="none", beta=0.5)
        counts += torch.stack((((distance_decision(out) == d) & dist_mask).sum(), dist_mask.sum(),
                               (error * dist_mask).sum(), (legal & dist_mask).sum(),
                               (((out.reach_logit >= 0) == reachable) & mask).sum(), mask.sum(),
                               ((out.distance.round() == d) & dist_mask).sum(),
                               (out.distance - d).abs().masked_fill(~dist_mask, 0.).sum()))
    return counts


def validation(model, batches, device, *, forced=False):
    sums = torch.zeros(8, device=device, dtype=torch.float64)
    for batch in batches:
        sums += terminal_counts(model, batch.to(device), forced=forced)
    correct, eligible, err, legal, reach_correct, nodes, rounded_hits, abs_error = sums.tolist()
    if not eligible or not nodes:
        raise ValueError("the validation split has no eligible nodes")
    return dict(correct=int(correct), eligible=int(eligible), distance_accuracy=correct / eligible,
                distance_loss=err / eligible, distance_loss_normalized=err / eligible / DISTANCE_SCALE,
                continuous_rounded_hits=int(rounded_hits), continuous_rounded_accuracy=rounded_hits / eligible,
                continuous_mae=abs_error / eligible, legal_pred=legal / eligible,
                reach_accuracy=reach_correct / nodes)


def ranking(val_id):
    return (val_id["distance_accuracy"], -val_id["distance_loss"])


def eligible_checkpoint(step, teacher_forcing_steps, *, tf_only=False):
    return not tf_only and step >= teacher_forcing_steps


def save_checkpoint(path, contents):
    scratch = path.with_suffix(".tmp")
    torch.save(contents, scratch)
    os.replace(scratch, path)


def fit(cache, out, config, seed, epochs, batch_size, lr, device, *, teacher_forcing_steps=0,
        resume_warmup=None, adaptive_clip=False, tf_only=False, policy=None):
    if policy is not None and (config.arm != "C" or config.distance_head_type != "classification"
                               or config.classification_channel != "codebook" or config.feedback_grad != "detach"
                               or tf_only or resume_warmup is not None or policy.seed != seed
                               or teacher_forcing_steps >= policy.settings["first_step"]):
        raise ValueError("S2-D01 requires paired C-cls, no resume and completed forcing")
    if tf_only and (resume_warmup is not None or teacher_forcing_steps):
        raise ValueError("constant TF cannot use a scheduled warmup or resume one")
    if epochs <= 0 or batch_size <= 0 or not math.isfinite(lr) or lr <= 0 or teacher_forcing_steps < 0:
        raise ValueError("invalid epochs, batch size, learning rate or teacher forcing duration")
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("best_id.pt", "last.pt", "training.jsonl", "steps.jsonl", "warmup.pt")):
        raise FileExistsError(f"training output already exists: {out}")
    resume = None
    if resume_warmup is not None:
        resume = torch.load(resume_warmup, map_location="cpu", weights_only=True)
        if resume.get("kind") != "plan014-explicit-tf-warmup-v1":
            raise ValueError("expected a shared teacher-forcing warmup checkpoint")
        if teacher_forcing_steps == 0:
            teacher_forcing_steps = resume["settings"]["teacher_forcing_steps"]
    torch.manual_seed(seed)
    slack_rng = random.Random(seed)
    teacher_rng = random.Random(f"plan014-teacher-forcing-{seed}")
    clip_history = [] if adaptive_clip else None
    model = LoopModel(config).to(device)
    train = CachedGraphs(cache, "train")
    val_id = CachedGraphs(cache, "val_id")
    if train.meta["format"] != val_id.meta["format"]:
        raise ValueError("train and val_id cache protocols differ")
    shuffle_rng = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate, generator=shuffle_rng)
    val_loader = DataLoader(val_id, batch_size=batch_size, collate_fn=collate)
    optimizer, scheduler = optimizer_for(model, lr, epochs * len(train_loader))
    if teacher_forcing_steps > epochs * len(train_loader):
        raise ValueError("teacher forcing duration exceeds the total training budget")
    best = None
    settings = dict(config=asdict(config), seed=seed, epochs=epochs, batch_size=batch_size,
                    initial_lr=lr, data_protocol=("plan014-stage0-v2/bands-b" if train.meta["format"] == FORMAT
                                                  else train.meta["format"]),
                    distance_loss_scale=DISTANCE_SCALE, normalized_distance_beta=DISTANCE_BETA,
                    teacher_forcing_steps=teacher_forcing_steps,
                    teacher_forcing="linear, independent paired d/r replacement per graph and boundary",
                    gradient_clipping="max(1,2*median(previous 100 preclip norms))" if adaptive_clip else "fixed 1",
                    splits_opened=["train", "val_id"], training_graphs=len(train),
                    validation_graphs=len(val_id), split_payload_sha256={
                        "train": train.meta["payload_sha256"], "val_id": val_id.meta["payload_sha256"]},
                    selection=["val_id.distance_accuracy", "-val_id.distance_loss"])
    if policy is not None:
        settings.update(intervention=policy.settings, selection=["last.pt"])
    if tf_only:
        settings.update(tf_only=True, teacher_forcing="constant 1, explicit d/r only",
                        teacher_forcing_steps=epochs * len(train_loader), selection=["last.pt"])
    first_epoch, skip_batches, global_step = 1, 0, 0
    previous_records = []
    loss_sum, max_norm = 0., 0.
    clipped_steps = measured_steps = 0
    if resume is not None:
        prior_settings = dict(resume["settings"])
        prior_settings["config"] = asdict(ModelConfig.from_checkpoint(prior_settings["config"]))
        if prior_settings["config"]["distance_head_type"] == config.distance_head_type == "regression":
            # The scalar regression path never consults categorical vocabulary settings.
            for key in ("num_distance_classes", "classification_channel"):
                prior_settings["config"][key] = settings["config"][key]
        if prior_settings != settings:
            raise ValueError("warmup configuration, optimizer budget or training/validation data differ")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        first_epoch, skip_batches, global_step = resume["epoch"], resume["batches_done"], resume["global_step"]
        if global_step != teacher_forcing_steps or (first_epoch - 1) * len(train_loader) + skip_batches != global_step:
            raise ValueError("invalid warmup update boundary")
        slack_rng.setstate(resume["slack_rng"])
        teacher_rng.setstate(resume["teacher_rng"])
        shuffle_rng.set_state(resume["epoch_shuffle_rng"])
        torch.set_rng_state(resume["torch_rng"])
        if torch.device(device).type == "cuda" and resume["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], device=device)
        clip_history = resume["clip_history"]
        loss_sum, max_norm = resume["epoch_loss_sum"], resume["epoch_max_norm"]
        clipped_steps = resume.get("epoch_clipped_steps", 0)
        measured_steps = resume.get("epoch_measured_steps", 0)
        # All completed epochs precede this mid-epoch TF boundary. Older
        # warmup snapshots may carry an ineligible best from those epochs.
        previous_records = [dict(row, selection_eligible=False, best_updated=False)
                            for row in resume["completed_epochs"]]
        del resume
    with (out / "training.jsonl").open("x", encoding="utf-8") as log, \
            (out / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as steps:
        for record in previous_records:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        for epoch in range(first_epoch, epochs + 1):
            # Replaying the epoch's shuffle and skipping consumed batches restores a mid-epoch fork.
            epoch_shuffle_rng = shuffle_rng.get_state()
            for batch_number, batch in enumerate(train_loader, 1):
                if batch_number <= skip_batches:
                    continue
                global_step += 1
                prob = 1. if tf_only else teacher_probability(global_step, teacher_forcing_steps)
                diagnostics = {}
                slack = slack_rng.randint(2, 6)
                update_lr = optimizer.param_groups[0]["lr"]
                loss, norm = train_update(model, batch.to(device), optimizer, scheduler, slack,
                                          teacher_prob=prob, teacher_rng=teacher_rng, clip_history=clip_history,
                                          diagnostics=diagnostics, transfers=(
                                              policy.prepare(batch, global_step, slack) if policy else None))
                steps.write(json.dumps(dict(step=global_step, epoch=epoch, batch=batch_number,
                                            slack=slack, lr=update_lr, loss=loss, preclip_norm=norm,
                                            clipped=norm > diagnostics["clip_limit"], **diagnostics),
                                       allow_nan=False) + "\n")
                loss_sum += loss
                max_norm = max(max_norm, norm)
                clipped_steps += int(norm > diagnostics["clip_limit"])
                measured_steps += 1
                if global_step == teacher_forcing_steps:
                    best_path = out / "best_id.pt"
                    best_ckpt = torch.load(best_path, weights_only=True, map_location="cpu") if best_path.exists() else None
                    save_checkpoint(out / "warmup.pt", dict(
                        kind="plan014-explicit-tf-warmup-v1", settings=settings, epoch=epoch, batches_done=batch_number,
                        global_step=global_step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), slack_rng=slack_rng.getstate(), teacher_rng=teacher_rng.getstate(),
                        epoch_shuffle_rng=epoch_shuffle_rng, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
                        clip_history=clip_history, epoch_loss_sum=loss_sum, epoch_max_norm=max_norm,
                        epoch_clipped_steps=clipped_steps, epoch_measured_steps=measured_steps,
                        best_score=best, best_checkpoint=best_ckpt, completed_epochs=previous_records))
                    del best_ckpt
            metrics = validation(model, val_loader, device)
            score = ranking(metrics)
            if not all(map(math.isfinite, score)):
                raise ValueError("nonfinite validation score")
            eligible = policy is None and eligible_checkpoint(global_step, teacher_forcing_steps, tf_only=tf_only)
            record = dict(epoch=epoch, train_loss=loss_sum / len(train_loader),
                          clipped_steps=clipped_steps, measured_steps=measured_steps,
                          clip_fraction=clipped_steps / measured_steps if measured_steps else None,
                          max_preclip_norm=max_norm, val_id=metrics, selection_eligible=eligible,
                          best_updated=eligible and (best is None or score > best))
            if tf_only:
                record["val_id_tf"] = validation(model, val_loader, device, forced=True)
            checkpoint = dict(**settings, epoch=epoch, model=model.state_dict(), val_id=metrics)
            if record["best_updated"]:
                best = score
                save_checkpoint(out / "best_id.pt", checkpoint)
            save_checkpoint(out / "last.pt", dict(**checkpoint, optimizer=optimizer.state_dict(),
                                                  scheduler=scheduler.state_dict(), best_score=best))
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            previous_records.append(record)
            skip_batches, loss_sum, max_norm = 0, 0., 0.
            clipped_steps = measured_steps = 0
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("A", "C0", "C"), required=True)
    parser.add_argument("--dist-enc", choices=("scalar", "scalar_fourier"), required=True)
    parser.add_argument("--distance-head-type", choices=("regression", "classification"), default="regression")
    parser.add_argument("--layers-per-round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ffn-mult", type=int, default=4)
    parser.add_argument("--feedback-grad", choices=("ste", "detach"), default="detach")
    parser.add_argument("--num-distance-classes", type=int, default=144)
    parser.add_argument("--classification-channel", choices=("codebook", "scalar"), default="codebook")
    parser.add_argument("--fourier-max-frequency", type=float, default=8.)
    parser.add_argument("--readout-scale", type=float, choices=(1., DISTANCE_SCALE), default=1.)
    parser.add_argument("--teacher-forcing-steps", type=int, default=0)
    parser.add_argument("--resume-warmup", type=Path)
    parser.add_argument("--adaptive-clip", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    config = ModelConfig(arm=args.arm, dist_enc=args.dist_enc, layers_per_round=args.layers_per_round,
                         d_model=args.d_model, n_heads=args.n_heads, ffn_mult=args.ffn_mult,
                         feedback_grad=args.feedback_grad, fourier_max_frequency=args.fourier_max_frequency,
                         readout_scale=args.readout_scale, distance_head_type=args.distance_head_type,
                         num_distance_classes=args.num_distance_classes, classification_channel=args.classification_channel)
    fit(args.cache, args.out, config, args.seed, args.epochs, args.batch_size, args.lr, args.device,
        teacher_forcing_steps=args.teacher_forcing_steps, resume_warmup=args.resume_warmup,
        adaptive_clip=args.adaptive_clip)


if __name__ == "__main__":
    main()
