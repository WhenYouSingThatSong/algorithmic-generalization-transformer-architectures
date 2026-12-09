"""Numerical checks of boundaries in the clean PLAN-014 local Transformer."""

from dataclasses import fields, replace

import torch

from stage1_model import LoopModel, ModelConfig


def _out_tensors(out):
    return (out.distance, out.reach_logit, out.pred_logits, out.pred_prob,
            out.self_attention, *out.state)


def _input_rows(inputs, rows):
    return type(inputs)(**{f.name: getattr(inputs, f.name)[rows] for f in fields(inputs)})


def _independent_diff(model, inputs, state, out):
    size = int(inputs.valid[0].sum())
    single = _input_rows(inputs, slice(0, 1))
    single = replace(single, valid=single.valid[:, :size], source=single.source[:, :size],
                     neighbors=single.neighbors[:, :size], weights=single.weights[:, :size],
                     edge_mask=single.edge_mask[:, :size])
    isolated = model.step(single, tuple(field[:1, :size] for field in state))
    comparisons = [(t[:1, :size], s) for t, s in zip(_out_tensors(out), _out_tensors(isolated))]
    # Hard STE logits can round/threshold near a boundary; compare the actual feedback too.
    max_error = max((a - b).abs().max().item() for a, b in comparisons)
    equal = all(torch.allclose(a, b, atol=1e-4, rtol=1e-4) for a, b in comparisons)
    return max_error, equal


def _local_check(model, inputs, state):
    d, r, h = state
    d = d.detach().requires_grad_()
    inputs = replace(inputs, base=inputs.base.detach().requires_grad_())
    out = model.step(inputs, (d, r, h))
    v = int(torch.nonzero(inputs.valid[0] & ~inputs.source[0])[0, 0])
    direct = torch.zeros_like(inputs.valid[0])
    direct[inputs.neighbors[0, v, inputs.edge_mask[0, v]]] = True
    excluded = inputs.valid[0] & ~direct
    excluded[v] = False
    grad, = torch.autograd.grad(out.distance[0, v], d, retain_graph=True)
    near = grad[0, direct & ~inputs.source[0]].abs().max().item()
    far = grad[0, excluded].abs().max().item()
    cross = grad[1].abs().max().item()
    source_id = torch.nonzero(inputs.source[0])[0, 0]
    reads_source = ((inputs.neighbors[0] == source_id) & inputs.edge_mask[0]).any(-1)
    distal = int(torch.nonzero(inputs.valid[0] & ~inputs.source[0] & ~reads_source)[0, 0])
    anchor_grad, = torch.autograd.grad(out.distance[0, distal], inputs.base)
    remote_anchor = anchor_grad.abs().max().item()
    with torch.no_grad():
        solo_error, solo_agrees = _independent_diff(model, inputs, (d, r, h), out)
        # Invalid indices/edge categories would fail at gather/embedding if used.
        sentinel = replace(inputs, neighbors=inputs.neighbors.masked_fill(~inputs.edge_mask, 99999),
                           weights=inputs.weights.masked_fill(~inputs.edge_mask, -999))
        bad_pad = (d.masked_fill(~inputs.valid, 99999), r.masked_fill(~inputs.valid, -999),
                   h.masked_fill(~inputs.valid.unsqueeze(-1), 99999))
        changed = model.step(sentinel, bad_pad)
        padding_delta = max((a - b).abs().max().item()
                            for a, b in zip(_out_tensors(out), _out_tensors(changed)))
    active = bool((out.distance[0, [v, distal]] > 0).all())
    return dict(passed=active and near > 0 and far == cross == remote_anchor == padding_delta == 0 and solo_agrees,
                distance_readout_active=active,
                target=v, direct_gradient_max=near, non_neighbor_gradient_max=far,
                remote_source_target=distal, remote_source_base_gradient_max=remote_anchor,
                cross_graph_gradient_max=cross, isolated_graph_diff_max=solo_error,
                isolated_graph_allclose=solo_agrees, padded_sentinels_diff_max=padding_delta)


def _interface_check(model, inputs, state):
    out = model.step(inputs, state)
    d_fb, r_fb, h_fb = out.state
    eligible = inputs.valid & ~inputs.source
    next_out = model.step(inputs, out.state)
    pred_grad, = torch.autograd.grad(next_out.distance[eligible].sum(), out.pred_logits,
                                     allow_unused=True, retain_graph=True)
    result = dict(predecessor_connected=pred_grad is not None, passed=pred_grad is None)
    if model.config.arm == "A":
        distance_grad, = torch.autograd.grad(d_fb.sum(), out.distance, retain_graph=True)
        reach_grad, = torch.autograd.grad(r_fb.sum(), out.reach_logit)
        exact_d = (d_fb == d_fb.round()).all().item()
        exact_r = ((r_fb == 0) | (r_fb == 1)).all().item()
        max_h = h_fb.abs().max().item()
        min_d = distance_grad[eligible].abs().min().item()
        min_r = reach_grad[eligible].abs().min().item()
        result.update(d_fb_sample=d_fb[0, inputs.valid[0]].detach().tolist(),
                      r_fb_sample=r_fb[0, inputs.valid[0]].detach().tolist(),
                      h_fb_sample=h_fb[0, 0, :4].detach().tolist(), h_fb_abs_max=max_h,
                      all_distance_integer=exact_d, all_reach_binary=exact_r,
                      distance_ste_abs_grad_min=min_d, reach_logit_ste_abs_grad_min=min_r,
                      passed=result["passed"] and exact_d and exact_r and max_h == 0 and min_d > 0 and min_r > 0)
    return result


@torch.no_grad()
def _unreached_check(model, inputs, first_target):
    hidden = model.step(inputs, model.initial_state(inputs)).state[2]
    d, r, _ = first_target
    r = r.to(d.dtype)
    mask = inputs.valid & (r == 0)
    base = model.step(inputs, (d, r, hidden))
    changes = {}
    for fill in (99999, -999):
        test = model.step(inputs, (d.masked_fill(mask, fill), r, hidden))
        changes[str(fill)] = max((a - b).abs().max().item()
                                 for a, b in zip(_out_tensors(base), _out_tensors(test)))
    n = int(mask.sum())
    return dict(passed=n > 0 and max(changes.values()) == 0, changed_nodes=n,
                output_max_abs_diff=changes)


def structural_checks(batch, device):
    """Run on two different-sized graphs. All weights and RNG changes are local to the check."""
    device = torch.device(device)
    if len(batch.depth) < 2:
        raise ValueError("the cross-graph check needs at least two graphs")
    sizes = batch.inputs.valid.sum(1)
    small, large = int(sizes.argmin()), int(sizes.argmax())
    if small == large:
        large = (small + 1) % len(batch.depth)
    rows = [small, large]
    inputs = _input_rows(batch.inputs, rows).to(device)
    first = tuple(t[rows].to(device) for t in batch.target(1))
    terminal_d, terminal_r, _ = batch.target(int(batch.depth.max()))
    d, r = terminal_d[rows].to(device), terminal_r[rows].to(device).float()
    field_names = sorted(f.name for f in fields(inputs))
    expected = sorted(("valid", "source", "base", "neighbors", "weights", "edge_mask"))
    local = dict(input_fields=field_names, padding_nodes=int((~inputs.valid).sum()), checks={})
    interface, unreached = dict(checks={}), dict(checks={})
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.enable_grad():
        for arm in ("A", "C"):
            for enc in ("scalar", "scalar_fourier"):
                # Model construction takes place on CPU before transfer.
                torch.random.default_generator.manual_seed(1401)
                model = LoopModel(ModelConfig(arm=arm, dist_enc=enc, layers_per_round=1,
                                              feedback_grad="ste")).to(device).eval()
                state = (d, r, model.initial_state(inputs)[2])
                key = f"{arm}/{enc}"
                interface["checks"][key] = _interface_check(model, inputs, state)
                unreached["checks"][key] = _unreached_check(model, inputs, first)
                # Exercise the differentiable part of the production distance output in
                # this Jacobian check. Saturation at zero would hide even a real leak.
                with torch.no_grad():
                    model.distance_head[-1].bias.fill_(4.)
                local["checks"][key] = _local_check(model, inputs, state)
                local["checks"][key]["probe_readout_bias"] = 4.
    for group in (local, interface, unreached):
        group["passed"] = all(test["passed"] for test in group["checks"].values())
    local["passed"] &= field_names == expected and local["padding_nodes"] > 0
    return dict(local=local, interface=interface, unreached=unreached)
