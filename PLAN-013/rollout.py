"""PLAN-013: the mod-23 Transformer with pre-write or pre-read interventions."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
import yaml

from events import counterfactual_edits, donor_rounds, draw_batch_gate, sample_mask, site_candidates

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/B-M6-Nodes32-ADD-L4H16D384-DeBERTa"
MODEL_CONFIG = ROOT / "experiments/model_interp/base_config-Nodes32-ADD/model_config.yaml"
VALUE = 3


def build_model():
    # experiments.model's legacy imports expect both the repository and experiments
    # on sys.path. Append so third-party packages can still resolve their dependencies.
    sys.path.extend(str(path) for path in (ROOT, ROOT / "experiments") if str(path) not in sys.path)
    from experiments.model import RecurrentTransformer
    from experiments.tokenizers import build_factored_tokenizer
    from Simtransformer.simtransformer.utils import EasyDict

    mc = EasyDict(yaml.safe_load(MODEL_CONFIG.read_text()))
    dc = yaml.safe_load((CONFIG / "data_config.yaml").read_text())
    tok = build_factored_tokenizer(dc)
    if (mc.num_layers, mc.num_heads) != (2, 16):
        raise ValueError("expected the original 2-layer, 16-head model configuration")
    mc.hidden_size = 128
    mc.vocab_sizes, mc.factors = tok.vocab_sizes, tok.factors
    return RecurrentTransformer(mc), tok


def blank_input(y, tok):
    x = y.clone()
    x[..., VALUE].masked_fill_(x[..., 0] == tok.syntax_tok2idx["VARIABLE"],
                               tok.value_tok2idx["EMPTY"])
    return x


def teacher_target(x, y, depths, depth):
    state = x.clone()
    available = (depths >= 0) & (depths <= depth)
    state[..., VALUE] = torch.where(available, y[..., VALUE], x[..., VALUE])
    return state


def state_loss(logits, target):
    # Same four equally weighted factors as the legacy fast / nointerm objectives.
    return sum(F.cross_entropy(head.flatten(0, 1), target[..., f].reshape(-1))
               for f, head in enumerate(logits[:4]))


def final_value_counts(value_logits, y, nodes):
    ok = value_logits.argmax(-1) == y[..., VALUE]
    return torch.stack((nodes.sum(), (ok & nodes).sum(), (ok | ~nodes).all(-1).sum()))


@dataclass
class Edits:
    donor_round: int
    rows: torch.Tensor
    positions: torch.Tensor
    constants: torch.Tensor
    shifts: torch.Tensor
    wanted: torch.Tensor

    def part(self, start, stop):
        keep = (self.rows >= start) & (self.rows < stop)
        return Edits(self.donor_round, self.rows[keep] - start, self.positions[keep], self.constants[keep],
                     self.shifts[keep], self.wanted[keep])


def schedule(y, info, rounds, site, gate_generator, slot_generator):
    """The independent gate gives both sites the same batch triggers."""
    if site not in ("clean", "write", "read"):
        raise ValueError(f"unknown intervention site: {site}")
    edits = {}
    counts = Counter(batches=1, examples=len(y))
    hit = torch.zeros(len(y), dtype=torch.bool)
    if site != "clean":
        active = draw_batch_gate(gate_generator, .05)
        counts["gate_on_batches"] = int(active)
        for d in range(rounds):
            candidates = site_candidates(info, d, site)
            counts["candidate_slots"] += int(candidates.sum())
            if not active:
                continue
            counts["candidates_in_open_batches"] += int(candidates.sum())
            mask = sample_mask(candidates, slot_generator, .5)
            requested = int(mask.sum())
            counts["requested_slots"] += requested
            if not requested:
                continue
            delta = torch.randint(1, 23, (requested,), generator=slot_generator)
            rows, pos, kept, constants, shifts = counterfactual_edits(info, mask, delta)
            counts["no_invertible_leaf"] += requested - len(rows)
            if len(rows):
                wanted = (y[rows, pos, VALUE] + delta[kept]) % 23
                edits[d] = Edits(donor_rounds(site, d), rows, pos, constants, shifts, wanted)
                counts["applied_slots"] += len(rows)
                hit[rows] = True
    counts["affected_examples"] = int(hit.sum())
    counts["clean_batches"] = int(not bool(hit.any()))
    return edits, counts


@torch.no_grad()
def donor_vectors(model, x, edits, chunk):
    """A donor at least as mature as the first write of this producer."""
    vectors = []
    training = model.training
    try:
        model.eval()
        for start in range(0, len(edits.rows), chunk):
            part = slice(start, start + chunk)
            rows, pos = edits.rows[part].to(x.device), edits.positions[part].to(x.device)
            constants, shifts = edits.constants[part].to(x.device), edits.shifts[part].to(x.device)
            source = x.index_select(0, rows)
            idx = torch.arange(len(rows), device=x.device)
            source[idx, constants, VALUE] = (source[idx, constants, VALUE] + shifts) % 23
            hidden = model.token_embedder(source)
            for _ in range(edits.donor_round):
                hidden, _ = model(hidden, True)
            vectors.append(hidden[idx, pos])
    finally:
        model.train(training)
    return torch.cat(vectors)


def rollout(model, x, y, info, group, rounds, edits, *, training, donor_chunk=4, curve=None):
    """Depth d targets after pass d+1. Apply each schedule to the incoming state."""
    continuous = group in ("C", "D")
    h = model.token_embedder(x) if continuous else x
    depths = info[..., 0]
    total = x.new_zeros((), dtype=torch.float32)
    counts = Counter()
    changed_rows = torch.zeros(len(x), dtype=torch.bool, device=x.device) if edits else None
    for d in range(rounds):
        event = edits.get(d)
        if event is not None and len(event.rows):
            rows, pos = event.rows.to(x.device), event.positions.to(x.device)
            wanted = event.wanted.to(x.device)
            h = h.clone()
            if continuous:
                replacement = donor_vectors(model, x, event, donor_chunk)
                with torch.no_grad():
                    before = model.output_layers[VALUE](h[rows, pos]).argmax(-1)
                    after = model.output_layers[VALUE](replacement).argmax(-1)
                h[rows, pos] = replacement
            else:
                before = h[rows, pos, VALUE]
                after = wanted
                h[rows, pos, VALUE] = after
            truth = y[rows, pos, VALUE]
            changed = after != before
            changed_rows[rows[changed]] = True
            counts["before_matches_truth"] += int((before == truth).sum())
            counts["after_matches_intended_wrong"] += int((after == wanted).sum())
            counts["after_differs_from_truth"] += int((after != truth).sum())
            counts["readout_changed"] += int(changed.sum())
            counts["changed_to_intended_wrong"] += int((changed & (after == wanted)).sum())
            counts["correct_to_wrong"] += int(((before == truth) & (after != truth)).sum())

        target = teacher_target(x, y, depths, d)
        if continuous:
            h, logits = model(h, True)
        else:
            logits = model(h)
            if training:
                h = target
            else:
                h = torch.stack([head.argmax(-1) for head in logits], -1)
                h[..., 4:] = 0
        total = total + state_loss(logits, target)
        if curve is not None:
            # Fixed question at every round: how many *final* node answers are correct?
            curve.append(final_value_counts(logits[VALUE].detach(), y, depths >= 0))
    if not continuous:
        total = total / rounds
    pred = torch.stack([head.detach().argmax(-1) for head in logits[:4]], -1)
    if changed_rows is not None:
        counts["examples_with_changed_readout"] = int(changed_rows.sum())
    return total, pred, counts
