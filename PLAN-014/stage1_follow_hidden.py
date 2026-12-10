"""Frozen b=0 hidden-state diagnostics. No parameter or checkpoint updates."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stage1_codebook_eval import write_csv
from stage1_data import collate
from stage1_eval import array, rate, with_fields
from stage1_model import distance_decision

DELAYS = (4, 8)
EXTRA = 50
SWAPS = (10, 50)


def zero_base(example):
    distance = np.where(example.distance < 0, -1, example.distance - example.base)
    return replace(example, base=0, distance=distance)


def batches(examples, batch_size, device):
    by_depth = defaultdict(list)
    for example in examples:
        by_depth[example.depth].append(zero_base(example))
    for h, group in sorted(by_depth.items()):
        for start in range(0, len(group), batch_size):
            yield h, collate(group[start:start+batch_size]).to(device)


def advance(model, batch, state, mode, t):
    if mode == "TF":
        state = with_fields(state, batch.target(t-1), model)
    return model.step(batch.inputs, state)


def reference_means(model, examples, batch_size, device):
    """Separate fixed H centroids for the two trajectories, with one vote per node."""
    sums = {mode: torch.zeros(model.config.d_model, device=device, dtype=torch.float64)
            for mode in ("FR", "TF")}
    count = 0
    for h, batch in batches(examples, batch_size, device):
        x = batch.inputs
        valid = x.valid & ~x.source
        count += int(valid.sum())
        for mode in sums:
            state = model.initial_state(x)
            for t in range(1, h+1):
                state = advance(model, batch, state, mode, t).state
            sums[mode] += model.hidden_in[0](state[2])[valid].double().sum(0)
    if not count:
        raise ValueError("empty b=0 ID reference")
    return {mode: (total/count).float() for mode, total in sums.items()}, count


def delayed_initial_states(model, x):
    """No source and no active anchor during the delay. Keep only the elapsed h."""
    inactive = replace(x, source=torch.zeros_like(x.source))
    state = model.initial_state(inactive)
    d0, r0, _ = model.initial_state(x)
    initial = {}
    for t in range(1, max(DELAYS)+1):
        state = model.step(inactive, state).state
        if t in DELAYS:
            initial[t] = (d0, r0, state[2])
    return initial


COUNT_KEYS = ("nodes", "reachable", "native_hits", "changed_hits", "native_legal", "changed_legal",
              "distance_changes", "reach_changes", "predecessor_changes", "logit_changes")


def comparison(native, changed, valid, target):
    distance, reached, parents = target
    finite = valid & reached
    first = distance_decision(native)
    other = distance_decision(changed)
    pred = native.pred_logits.argmax(-1)
    alt = changed.pred_logits.argmax(-1)
    legal = parents.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
    alt_legal = parents.gather(-1, alt.unsqueeze(-1)).squeeze(-1)
    diff = torch.stack(((native.distance_logits - changed.distance_logits).abs().amax(-1),
                        (native.reach_logit-changed.reach_logit).abs(),
                        (native.pred_logits-changed.pred_logits).abs().amax(-1)), dim=-1)
    largest = diff.amax(-1).masked_fill(~valid, 0.)
    masks = (valid, finite, finite & (first == distance), finite & (other == distance),
             finite & legal, finite & alt_legal, valid & (first != other),
             valid & ((native.reach_logit >= 0) != (changed.reach_logit >= 0)),
             valid & (pred != alt), largest != 0)
    return torch.stack([m.sum() for m in masks] + [largest.max().double()])


def summarize(parts, allow_empty=False, **header):
    values = torch.stack(parts).cpu().numpy()
    row = dict(**header, **dict(zip(COUNT_KEYS, values[:, :-1].sum(0).astype(int).tolist())),
               max_abs_logit_change=float(values[:, -1].max()))
    n, k = row["nodes"], row["reachable"]
    if not (0 <= k <= n and (n or allow_empty) and np.isfinite(row["max_abs_logit_change"])):
        raise ValueError("invalid output comparison")
    if not n:
        row["max_abs_logit_change"] = None
    for key in ("native_hits", "changed_hits", "native_legal", "changed_legal"):
        if not 0 <= row[key] <= k:
            raise ValueError("inconsistent reachable counts")
    for key in COUNT_KEYS[6:]:
        if not 0 <= row[key] <= n:
            raise ValueError("inconsistent changed-output counts")
    row.update(native_accuracy=rate(row["native_hits"], k), changed_accuracy=rate(row["changed_hits"], k),
               native_pred_legal=rate(row["native_legal"], k), changed_pred_legal=rate(row["changed_legal"], k))
    return row


def hidden_values(model, previous, hidden, centroid, valid):
    h, prev = hidden[valid], previous[valid]
    norm = torch.linalg.vector_norm(h, dim=-1)
    cos = F.cosine_similarity(h, prev, dim=-1, eps=1e-12)
    defined = (norm > 0) & (torch.linalg.vector_norm(prev, dim=-1) > 0)
    post = model.hidden_in[0](h)
    rms = (post-centroid).square().mean(-1).sqrt()
    return torch.stack((norm, cos.masked_fill(~defined, float("nan")), rms), dim=-1).cpu().numpy()


def select_one(eligible, seeds):
    """Pick once per graph and window, sharing the node across swap directions."""
    chosen = torch.zeros_like(eligible)
    for i, (row, seed) in enumerate(zip(array(eligible), array(seeds))):
        nodes = np.flatnonzero(row)
        if len(nodes):
            chosen[i, int(np.random.default_rng(int(seed)).choice(nodes))] = True
    return chosen


def measure(model, batch, h, split, refs, dynamics, delays, swaps, singles):
    x = batch.inputs
    valid = x.valid & ~x.source
    delayed = delayed_initial_states(model, x)
    # The ID reference subset is excluded only from the geometry measurements.
    holdout = valid & (batch.seeds[:, None] % 2 == 1) if split == "test_id" else valid
    for mode in (("FR", "TF") if refs else ("FR",)):
        state = model.initial_state(x)
        steady = {}
        selected = {}
        eligible = valid.clone()
        for t in range(1, h+EXTRA+1):
            label = f"t{t}" if t < h else f"H+{t-h}"
            native = advance(model, batch, state, mode, t)
            if mode == "FR":
                for lag, branch in delayed.items():
                    shifted = model.step(x, branch)
                    delayed[lag] = shifted.state
                    delays[split, lag, label].append(comparison(native, shifted, valid, batch.target(t)))
            if refs:
                dynamics[split, mode, label].append(
                    hidden_values(model, state[2], native.state[2], refs[mode], holdout))
                if t >= h:
                    distance, reached, _ = batch.target(t)
                    eligible &= reached & (native.reach_logit >= 0) & (distance_decision(native) == distance)
                if t-h in SWAPS:
                    selected[t-h] = select_one(eligible, batch.seeds)
                if t == h or t-h in SWAPS:
                    steady[t-h] = native.state
            state = native.state

        for offset in SWAPS if refs else ():
            for receiver, donor in ((0, offset), (offset, 0)):
                start = steady[receiver]
                altered = (start[0], start[1], steady[donor][2])
                next_t = h+receiver+1
                clean = advance(model, batch, start, mode, next_t)
                changed = advance(model, batch, altered, mode, next_t)
                swaps[split, mode, receiver, donor].append(comparison(clean, changed, valid, batch.target(next_t)))
                chosen = selected[offset]
                single_h = torch.where(chosen.unsqueeze(-1), altered[2], start[2])
                one = advance(model, batch, (start[0], start[1], single_h), mode, next_t)
                singles[split, mode, receiver, donor].append(comparison(clean, one, chosen, batch.target(next_t)))


def geometry_rows(dynamics, reference_nodes):
    for (split, mode, label), parts in dynamics.items():
        values = np.concatenate(parts)
        if not len(values):
            continue
        row = dict(split=split, mode=mode, round=label, nodes=len(values), reference_nodes=reference_nodes)
        row["raw_norm_max"] = float(values[:, 0].max())
        for i, key in enumerate(("raw_norm", "adjacent_cosine", "post_ln_rms_to_id")):
            data = values[:, i]
            if key == "adjacent_cosine":
                data = data[~np.isnan(data)]
            if not np.isfinite(data).all() or (key != "adjacent_cosine" and len(data) != len(values)):
                raise ValueError("invalid hidden-state statistics")
            row[key + "_n"] = len(data)
            row[key + "_mean"] = float(data.mean(dtype=np.float64)) if len(data) else None
            row[key + "_p95"] = float(np.quantile(data, .95)) if len(data) else None
        yield row


def fragment(arm, delayed, geo, swap, singles, nref, nhold):
    lines = [f"### {arm}-cls · b=0 延迟激活与隐藏态", "",
             "两划分均把源点底数及可达真值平移到 b=0。关闭源点标志并从全未达运行 4 或 8 轮，再重新激活源点，"
             "将 d/r 恢复为正常初态，只继承延迟分支的 h。按激活后相同相对轮次与自由运行逐节点比对至 H+50。"
             "前三头原始 logits 中任一分量不同即计一次变化，分母为有效非源节点；距离精确与前驱合法率只计真值可达非源节点。",
             "", "|划分|延迟|H 轮 logits 变化节点 / 总数|H 轮距离命中（原始→延迟）|H+50 轮 logits 变化节点 / 总数|",
             "|---|---:|---:|---:|---:|"]
    for r in delayed:
        if r["round"] == "H+0":
            end = next(a for a in delayed if a["split"] == r["split"] and
                       a["delay"] == r["delay"] and a["round"] == "H+50")
            lines.append(f"|{r['split']}|{r['delay']}|{r['logit_changes']}/{r['nodes']}|"
                         f"{r['native_hits']}→{r['changed_hits']} / {r['reachable']}|"
                         f"{end['logit_changes']}/{end['nodes']}|")
    if geo:
        lines += ["", f"test_id 偶数图种子 {nref} 图构建参照，奇数图种子 {nhold} 图为留出集。"
                  "对 FR 与 TF 分别取参照图各自 H 轮有效非源节点的 hidden_in[0] 输出质心，"
                  "即原模型隐藏态 LayerNorm 后、线性投影前。下表报告留出 ID 和全部 depth20 的逐节点 RMS 距离均值。"
                  "原始 h 的相邻余弦跳过零向量；TF 只替换显式字段，隐藏态随本分支滚动。",
                  "", "|划分|轨迹|轮次|节点数|平均原始范数|最大原始范数|平均相邻余弦|平均 LN 后参照距离|", "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in geo:
            if r["round"].startswith("t") or r["round"] in ("H+0", "H+10", "H+50"):
                cosine = r["adjacent_cosine_mean"]
                cell = "未定义" if cosine is None else f"{cosine:.6f}"
                lines.append(f"|{r['split']}|{r['mode']}|{r['round']}|{r['nodes']}|"
                             f"{r['raw_norm_mean']:.6f}|{r['raw_norm_max']:.6f}|{cell}|{r['post_ln_rms_to_id_mean']:.6f}|")
        lines += ["", "全图同时置换。包括源点在内，每个节点用自身另一稳态轮次的 h 替换接收轮 h，保留接收端显式字段。"
                  "每次独立读取下一步，H+50 作接收轮时读取 H+51。", "",
                  "|划分|轨迹|接收偏移←供体偏移|距离命中（原始→置换）|前驱合法（原始→置换）|可达分母|",
                  "|---|---|---|---:|---:|---:|"]
        for r in swap:
            lines.append(f"|{r['split']}|{r['mode']}|{r['receiver_extra']}←{r['donor_extra']}|"
                         f"{r['native_hits']}→{r['changed_hits']}|{r['native_legal']}→{r['changed_legal']}|{r['reachable']}|")
        lines += ["", "单点置换。每图从 H 至 H+k（含两端）始终可达且距离与可达位均正确的非源节点中，"
                  "按图种子等概率抽一个。两个方向共用该节点，只换它的 h，只计该节点下一步。"
                  "无合格点的图单列，零分母下比例留空。两表的干预范围及统计群体均不同。", "",
                  "|划分|轨迹|接收偏移←供体偏移|距离命中（原始→置换）|前驱合法（原始→置换）|合格图 / 总图|无合格点图|",
                  "|---|---|---|---:|---:|---:|---:|"]
        for r in singles:
            lines.append(f"|{r['split']}|{r['mode']}|{r['receiver_extra']}←{r['donor_extra']}|"
                         f"{r['native_hits']}→{r['changed_hits']}|{r['native_legal']}→{r['changed_legal']}|"
                         f"{r['nodes']}/{r['graphs']}|{r['no_eligible_graphs']}|")
    return "\n".join(lines)+"\n"


@torch.inference_mode()
def run_hidden_follow(model, data, device, batch_size, out):
    model.eval()
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    arm = model.config.arm
    if not model.uses_codebook:
        raise ValueError("frozen follow-up expects classification codebooks")
    ids = list(data["test_id"])
    deep = list(data["depth20"])
    if len(set(ex.seed for ex in ids + deep)) != len(ids) + len(deep):
        raise ValueError("duplicate graph seed across hidden-state probe splits")
    reference = [ex for ex in ids if ex.seed % 2 == 0]
    refs, count = {}, 0
    if arm == "C":
        if not reference or len(reference) == len(ids):
            raise ValueError("need both even and odd ID graph seeds for disjoint reference and holdout")
        refs, count = reference_means(model, reference, batch_size, device)
    dynamics, delays, swaps = defaultdict(list), defaultdict(list), defaultdict(list)
    singles = defaultdict(list)
    for split, examples in (("test_id", ids), ("depth20", deep)):
        for h, batch in batches(examples, batch_size, device):
            measure(model, batch, h, split, refs, dynamics, delays, swaps, singles)
    delayed = [summarize(parts, split=s, delay=d, round=t) for (s,d,t), parts in delays.items()]
    swap = [summarize(parts, split=s, mode=m, receiver_extra=r, donor_extra=d)
            for (s,m,r,d), parts in swaps.items()]
    single_rows = []
    for (split, mode, receiver, donor), parts in singles.items():
        row = summarize(parts, allow_empty=True, split=split, mode=mode, receiver_extra=receiver,
                        donor_extra=donor, graphs=len(data[split]))
        if not row["reachable"] == row["nodes"] <= row["graphs"]:
            raise ValueError("invalid single-node swap denominator")
        row["no_eligible_graphs"] = row["graphs"] - row["nodes"]
        single_rows.append(row)
    geo = list(geometry_rows(dynamics, count))
    if arm in ("A", "C0") and any(r["logit_changes"] for r in delayed):
        raise ValueError("delayed activation changed logits without hidden-state feedback")
    for split, examples in (("test_id", ids), ("depth20", deep)):
        n = sum(len(ex.neighbors)-1 for ex in examples)
        holdout_n = sum(len(ex.neighbors)-1 for ex in examples if split == "depth20" or ex.seed % 2)
        if not n or any(r["nodes"] != n for r in delayed+swap if r["split"] == split and
                        r.get("round", "H+").startswith("H+")):
            raise ValueError("invalid post-H intervention denominator")
        if any(r["nodes"] != holdout_n for r in geo if r["split"] == split and r["round"].startswith("H+")):
            raise ValueError("invalid geometry denominator")
    write_csv(out / "hidden-delay.csv", delayed, [])
    if arm == "C":
        write_csv(out / "hidden-swap.csv", swap, [])
        write_csv(out / "hidden-single-swap.csv", single_rows, [])
        write_csv(out / "hidden-dynamics.csv", geo, [])
    (out / "hidden.md").write_text(fragment(arm, delayed, geo, swap, single_rows, len(reference), len(ids)-len(reference)),
                                   encoding="utf8")
