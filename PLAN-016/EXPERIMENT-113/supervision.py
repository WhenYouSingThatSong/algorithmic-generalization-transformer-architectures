"""D2 and D3. Keep the original transplant. Only change which clean losses are active."""
import numpy as np
import torch
from torch.nn import functional as F
from stage1_model import distance_loss_per_node, round_loss
from stage2_transfer import Policy as D1

ARMS = ("D2", "D3")


def exclusions(batch, groups, rounds):
    """True entries exclude reach, distance or predecessor loss, respectively."""
    x = batch.inputs
    valid = (x.valid & ~x.source).numpy()
    source = x.source.numpy()
    neighbors, weights = x.neighbors.numpy(), x.weights.numpy()
    truth = np.where(batch.reached.numpy(), batch.distance.numpy(), np.inf)
    parents = batch.parents.numpy()
    last = len(truth)-1
    masks = np.zeros((rounds+1, 3, *valid.shape), dtype=bool)
    for t, sites in groups.items():
        for i, _, s in sites:
            d = truth[min(t, last), i].copy()
            if not (d[s.target] == s.truth and d[s.donor] == s.truth+s.delta):
                raise ValueError("site truth mismatch")
            d[s.target] = d[s.donor]
            w = np.where(weights[i] > 0, weights[i], np.inf)
            for r in range(t+1, rounds+1):
                j = min(r, last)
                clean = truth[j, i]
                cost = d[neighbors[i]] + w
                d = cost.min(axis=-1)
                d[source[i]] = clean[source[i]]
                reached = np.isfinite(d)
                opt = (cost == d[:, None]) & reached[:, None]
                eligible = valid[i] & np.isfinite(clean)
                masks[r, 0, i] = valid[i] & (reached != np.isfinite(clean))
                masks[r, 1, i] = eligible & (d != clean)
                masks[r, 2, i] = eligible & (opt != parents[j, i]).any(axis=-1)
                # Process ties on this step before terminating. Equal distances
                # determine the entire future since there is only one injection.
                if np.array_equal(d, clean):
                    break
    return masks

def downstream_hold(batch, groups, reference):
    """Experiment 103 hold: reference distance wrong and clean distance unchanged."""
    hold = np.zeros_like(reference[:, 1])
    truth = np.where(batch.reached.numpy(), batch.distance.numpy(), np.inf)
    last = len(truth)-1
    counts = {}
    for t, sites in groups.items():
        for i, graph, site in sites:
            # The injected target is never a downstream loss, even on cycles.
            for r in range(t+1, len(hold)):
                same = truth[min(r-1,last), i] == truth[min(r,last), i]
                hold[r, i] = reference[r, 1, i] & same
                hold[r, i, site.target] = False
            counts[graph] = hold[t+1:, i].sum(axis=1).tolist()
    return hold, counts


def masked_loss(out, x, target, skip, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    d, reached, parents = target
    eligible = x.valid & ~x.source
    reachable = eligible & reached
    valid = (eligible & ~skip[0], reachable & ~skip[1], reachable & ~skip[2])
    reach = F.binary_cross_entropy_with_logits(
        out.reach_logit, reached.to(out.reach_logit.dtype), reduction="none")
    dist = distance_loss_per_node(out, d, reachable)
    pred = -((out.pred_prob.float() * parents).sum(dim=-1) + 1e-8).log()
    if arm == "D3":
        # All three terms at selected hold sites are zero. Keep D1 denominators.
        return ((reach * valid[0]).sum() / eligible.sum().clamp_min(1)
                + (dist * valid[1] + pred * valid[2]).sum() / reachable.sum().clamp_min(1))
    return sum((value * mask).sum() / mask.sum().clamp_min(1)
               for value, mask in zip((reach, dist, pred), valid, strict=True))

class Intervention:
    def __init__(self, batch, original, rounds, arm):
        self.arm = arm
        self.base = original
        self.groups = original.groups
        self.observe = original.observe
        skip = exclusions(batch, original.groups, rounds)
        hold, self.hold_counts = downstream_hold(batch, original.groups, skip)
        if arm == "D3":
            skip = np.repeat(hold[:, None], 3, axis=1)
        self.active = skip.any(axis=(1, 2, 3))
        self.skip = torch.from_numpy(skip)
        self.skipped = skip.sum(axis=(0, 2, 3)).tolist()
        self.parent_only = int((skip[:, 2] & ~skip[:, 1]).sum())

    def __call__(self, *args):
        return self.base(*args)

    def loss(self, t, out, inputs, target):
        if not self.active[t]:
            return round_loss(out, inputs, target)
        self.skip = self.skip.to(inputs.valid.device)
        return masked_loss(out, inputs, target, self.skip[t], self.arm)

    def diagnostics(self):
        report = self.base.diagnostics()
        for event in report["transfers"]:
            event["downstream_hold_by_round"] = self.hold_counts[event["graph"]]
        return dict(**report, skipped=self.skipped, parent_only=self.parent_only)

class Policy(D1):
    def __init__(self, seed, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(seed)
        self.arm = arm
        rule = ("pure_bellman_truth_copy_per_head_remaining_count" if arm == "D2"
                else "zero_downstream_hold_all_heads_original_count")
        self.settings.update(arm=arm+"-cls", experiment="PLAN-016/113", supervision=rule,
                             sampling_stream=self.settings["protocol"], protocol="plan016-113-"+arm)
        if arm == "D3":
            self.settings["downstream_hold_weight"] = 0.0

    def prepare(self, batch, step, slack):
        original = super().prepare(batch, step, slack)
        if original is not None:
            return Intervention(batch, original, int(batch.depth.max()) + slack, self.arm)
