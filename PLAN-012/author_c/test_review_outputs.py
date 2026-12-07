"""Regressions for probe denominators and paired natural-rollout phase masks."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from beyond_tasks.review_probes import ENDPOINTS, LENGTHS, SEEDS, TASKS, export, probe_rows
from .review_ford import compare


def probe_report(task, k, events):
    def outcomes(n):
        return dict(events=n, recipient=n, donor=0, counterfactual=0, other=0,
                    mean_probability_change={name: 0. if n else None for name in ENDPOINTS[:3]})
    return dict(task=task, training="normal", probe="three-endpoint", length=6, budget=6,
                split="dev", prefix_step=k, require_decoded=False, constructed_pairs=dict(used=8),
                results=[dict(after_round=r, site=site, position=pos, intermediate_readout={},
                              all_applied=outcomes(8), both_clean_correct=outcomes(events))
                         for r in (k, k+1) for site, pos in (("eq", 6), ("prefix_pos", 1))])


class ReviewOutputs(unittest.TestCase):
    def test_full_export_keeps_empty_conditions_and_all_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in TASKS:
                for seed in SEEDS:
                    folder = root / f"c{seed}" / task
                    (folder / "checkpoints").mkdir(parents=True)
                    for k in (1, 2, 3):
                        for step in range(5000, 100001, 5000):
                            data = probe_report(task, k, 0 if step == 5000 else 7)
                            path = folder / "checkpoints" / f"step-{step:08d}-dev-l6-prefix{k}.json"
                            path.write_text(json.dumps(data), encoding="utf-8")
                    for split, filename in (("dev", "dev-trajectory.json"), ("test", "test.json")):
                        data = dict(task=task, training="normal", model="mr", split=split, probe="clean",
                                    results=[dict(length=n, rounds=n, correct=1, examples=2, accuracy=.5)
                                             for n in LENGTHS])
                        (folder / filename).write_text(json.dumps(data), encoding="utf-8")
            export(root, root / "out")
            for name, expected in (("mr-all", 2160), ("mr-final", 108), ("mr-lengths", 72)):
                with (root / "out" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), expected)
                if name == "mr-all":
                    self.assertEqual(sum(row["both_events"] == "0" for row in rows), 108)
                    self.assertEqual(rows[0]["both_delta_p_counterfactual"], "")

    def test_missing_condition_fails(self):
        data = probe_report(TASKS[0], 1, 3)
        data["results"].pop()
        with self.assertRaisesRegex(ValueError, "Missing conditions"):
            probe_rows(data, TASKS[0], 17, 5000, 1)

    def test_phases_and_previous_neighborhood_use_paired_masks(self):
        nodes = np.arange(4)
        weights = (np.abs(nodes[:, None] - nodes) == 1).astype("float32")[None]
        reached = (nodes[None, :] <= nodes[:, None])[None]
        parent = np.maximum(nodes-1, 0)[None]
        p = np.where(reached, parent, nodes)
        d = np.where(reached, nodes, 0).astype("float32")
        arrays = dict(source=np.array([0]), lengths=np.array([4]), weights=weights, pi=p,
                      d=d, reached=reached, parent=parent)
        data = SimpleNamespace(fields={k: torch.from_numpy(v) for k, v in arrays.items()})
        clean = tuple(a[:, [1, 2, 3, 3]].swapaxes(0, 1) for a in (p, d, reached))
        noisy = tuple(a.copy() for a in clean)
        noisy[1][0, 0, 1] += .3
        noisy[0][1, 0, 1] = 1
        result = compare(data, {"C": clean, "D": noisy}, .01)
        rows = {(row["round"], row["arm"], row["group"]): row for row in result["rounds"]}
        for arm in ("C", "D"):
            self.assertEqual(rows[2, arm, "update_after_correct_discrete_neighborhood"]["nodes"], 1)
            self.assertEqual(rows[2, arm, "update_after_correct_neighborhood_with_distance"]["nodes"], 0)
            self.assertEqual(rows[2, arm, "final_node_pending_descendant"]["nodes"], 1)
            self.assertEqual(rows[3, arm, "at_or_after_last_hint"]["nodes"], 3)
        self.assertEqual(rows[2, "D", "all"]["right_to_wrong"], 1)
        self.assertEqual(rows[3, "D", "all"]["wrong_to_right"], 2)
        self.assertIsNone(rows[2, "D", "at_or_after_last_hint"]["distance_mae"])
