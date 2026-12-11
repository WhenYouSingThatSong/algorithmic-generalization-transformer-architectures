"""Frozen follow-up: separate first and recurrent free-running error episodes."""

from collections import Counter, defaultdict
from functools import partial
import csv
from pathlib import Path

import numpy as np
import torch

from stage1_codebook_eval import write_csv
from stage1_eval import ERROR_CLASSES, rate
from stage1_frozen_audit import table
from stage1_frozen_rollout import collect_batch, measurement


EXTENDED = {"test_id", "depth20", "sparse"}
CHANGES = ("model_only", "truth_only", "both_changed")
STATES = ("start", "pre", "post")
STATE_FIELDS = ("pred_reach", "pred_d", "true_reach", "true_d")
EPISODE_COLUMNS = [
    "split", "graph_seed", "node", "base", "H", "end", "episode", "kind", "phase", "direction",
    "start_round", "last_wrong_round", "recovered_at", "lag", "next_error", "correct_at_H", "correct_at_end",
    "change", "onset_change", "target_same_since_start", "pred_reach_changed", "pred_d_changed",
    "true_reach_changed", "true_d_changed",
    *(f"{s}_{k}" for s in STATES for k in STATE_FIELDS),
]


def change(before, after):
    """Compare semantic states, ignoring predicted distance while predicted unreachable."""
    pr, pd, tr, td = before
    nr, nd, sr, sd = after
    prediction_changed = pr != nr or (pr and pd != nd)
    truth_changed = (tr, td) != (sr, sd)
    if prediction_changed and truth_changed:
        return "both_changed"
    if prediction_changed:
        return "model_only"
    if truth_changed:
        return "truth_only"
    raise ValueError("a recovery requires a semantic state change")


def episodes(split, ex, trace, end):
    """Emit maximal runs of wrong joint states; the first subsequent correct step ends a run."""
    guesses, reaches, correct, kinds = (a[:end, :len(ex.neighbors)] for a in trace)
    wrong = ~correct
    wrong[:, ex.source] = False
    for node in np.flatnonzero(wrong.any(axis=0)):
        def state(t):
            d = int(ex.distance[min(t, ex.depth), node])
            return int(reaches[t-1, node]), int(guesses[t-1, node]), int(d >= 0), d if d >= 0 else None

        # Index one is t=1. A sentinel exit at end+1 denotes a censored episode.
        edges = np.flatnonzero(np.diff(wrong[:, node], prepend=False, append=False)) + 1
        starts, exits = edges[::2].tolist(), edges[1::2].tolist()
        for index, (start, exit_at) in enumerate(zip(starts, exits, strict=True)):
            code = int(kinds[start-1, node])
            if not 1 <= code <= len(ERROR_CLASSES):
                raise ValueError("joint error has no direction")
            first, before = state(start), state(exit_at-1)
            recovered = exit_at <= end
            after = state(exit_at) if recovered else (None,) * 4
            item = dict(split=split, graph_seed=ex.seed, node=int(node), base=ex.base, H=ex.depth, end=end,
                        episode=index+1, kind="first" if index == 0 else "relapse",
                        phase="through_H" if start <= ex.depth else "post_H", direction=ERROR_CLASSES[code-1],
                        start_round=start, last_wrong_round=exit_at-1,
                        recovered_at=exit_at if recovered else None, lag=exit_at-start if recovered else None,
                        next_error=starts[index+1] if index+1 < len(starts) else None,
                        correct_at_H=int(correct[ex.depth-1, node]) if start <= ex.depth else None,
                        correct_at_end=int(correct[-1, node]))
            for label, values in zip(STATES, (first, before, after)):
                item.update({f"{label}_{key}": value for key, value in zip(STATE_FIELDS, values)})
            if recovered:
                item.update(change=change(before, after), onset_change=change(first, after),
                            target_same_since_start=int(first[2:] == after[2:]))
                for i, key in enumerate(STATE_FIELDS):
                    item[key+"_changed"] = int(before[i] != after[i])
            yield item


def count_episode(totals, event):
    for window, cutoff in (("H", event["H"]), ("end", event["end"])):
        if event["start_round"] > cutoff:
            continue
        recovered = event["recovered_at"]
        for direction in ("all", event["direction"]):
            c = totals[window, event["phase"], event["kind"], direction]
            c["episodes"] += 1
            c["observable"] += int(event["start_round"] < cutoff)
            if recovered is None or recovered > cutoff:
                continue
            c["recovered"] += 1
            c[event["change"]] += 1
            c["onset_" + event["onset_change"]] += 1
            c["same_target_since_start"] += event["target_same_since_start"]
            c["relapse_observable"] += int(recovered < cutoff)
            c["relapsed"] += int(event["next_error"] is not None and event["next_error"] <= cutoff)


def recovery_summary(split, totals):
    horizons = [("H", "through_H"), ("end", "through_H")]
    if split in EXTENDED:
        horizons.append(("end", "post_H"))
    for window, phase in horizons:
        for kind in ("first", "relapse"):
            for direction in ("all", *ERROR_CLASSES):
                c = totals[window, phase, kind, direction]
                yield dict(split=split, window=window, phase=phase, kind=kind, direction=direction,
                           episodes=c["episodes"], observable=c["observable"],
                           no_followup=c["episodes"] - c["observable"], recovered=c["recovered"],
                           censored=c["episodes"] - c["recovered"],
                           recovery_rate=rate(c["recovered"], c["observable"]),
                           **{k: c[k] for k in CHANGES},
                           **{"onset_"+k: c["onset_"+k] for k in CHANGES},
                           same_target_since_start=c["same_target_since_start"],
                           relapse_observable=c["relapse_observable"], relapsed=c["relapsed"],
                           relapse_rate=rate(c["relapsed"], c["relapse_observable"]))


def recovery_markdown(out, summaries, rollout):
    through = []
    extended = []
    for row in summaries:
        if row["direction"] != "all":
            continue
        kind = "首错" if row["kind"] == "first" else "复发"
        counts = [row["episodes"], f'{row["recovered"]}/{row["observable"]}',
                  *(row[k] for k in CHANGES), row["same_target_since_start"],
                  f'{row["relapsed"]}/{row["relapse_observable"]}']
        if row["window"] == "H":
            through.append([row["split"], kind, *counts])
        elif row["split"] in EXTENDED:
            start = "≤ H" if row["phase"] == "through_H" else "> H"
            extended.append([row["split"], start, kind, *counts])
    header = ["分段", "错段", "恢复/可观察", "仅预测变", "仅真值变", "两者变",
              "首尾真值相同", "再错/可观察"]
    points = []
    for r in rollout:
        if r["split"] not in EXTENDED or r["bucket"] != "all":
            continue
        if r["axis"] == "terminal":
            offset = 0
        elif r["axis"] == "extra" and r["index"] in (5, 10, 20, 50):
            offset = r["index"]
        else:
            continue
        points.append([r["split"], offset, r["distance_nodes"], r["distance_nodes"]-r["fr_hits"],
                       r["distance_nodes"]-r["tf_hits"], r["valid_nodes"]-r["fr_joint_hits"]])
    points.sort()
    lines = [
        f"### {out.name} · 自然恢复与复发",
        "只跟踪自由运行中的有效非源节点。可达位须正确，真实可达时距离众数也须正确。连续错误算一段，"
        "每个节点第一段记为首错，回到正确后再次偏离记为复发，同一节点可有多个复发段。"
        "恢复取首次重新符合当轮真值；再错取这次恢复后的下一段起点。分母排除在观察截止轮才发生的起点或恢复。"
        "分母为零时只列计数。三种变化比较恢复前一轮与恢复轮，未达时距离不参与状态判定。"
        "首尾真值相同另比较错段起点与恢复轮。各列描述观测转移，不推断内部机制。",
        "截至每图 H 的分段统计", table(["划分", *header], through),
        "截至每图 H+50 的分段统计，按错段起点拆分，与上表重叠。", table(["划分", "起点", *header], extended),
        "长展开各检查点的距离错误和联合错误。距离分母取真实可达非源节点，联合错误覆盖全部非源节点。",
        table(["划分", "H 后轮数", "距离分母", "自由距离错", "TF 距离错", "自由联合错"], points),
    ]
    (out / "recovery.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def run_rollout_follow(model, data, device, batch_size, out, *, record=None):
    """Repeat the original graph order and counters. Only sparse gains extra steps."""
    model.eval()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summaries = [], []
    result = {}
    path = out / "recovery-episodes.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        for split, dataset in data.items():
            observe = partial(record, split) if record is not None else None
            extra = 50 if split in EXTENDED else 0
            totals, counts = defaultdict(Counter), defaultdict(Counter)
            for i in range(0, len(dataset), batch_size):
                examples = dataset[i:i+batch_size]
                history = collect_batch(model, examples, device, extra, totals, record=observe)
                for ex, trace in zip(examples, zip(*history), strict=True):
                    for event in episodes(split, ex, trace, ex.depth + extra):
                        writer.writerow(event)
                        count_episode(counts, event)
            for (axis, index, bucket), c in list(totals.items()):
                if axis == "round":
                    totals["overall", "all", bucket].update(c)
            result[split] = {}
            for key, counter in sorted(totals.items()):
                row = dict(split=split, **measurement(key, counter))
                rows.append(row)
                if row["bucket"] == "all" and row["axis"] in ("overall", "terminal"):
                    result[split][row["axis"]] = row
            summaries.extend(recovery_summary(split, counts))
    tmp.replace(path)
    write_csv(out / "follow-rollout.csv", rows, [])
    write_csv(out / "recovery-summary.csv", summaries, [])
    recovery_markdown(out, summaries, rows)
    return result
