import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from stage1_data import prepare_split, CachedGraphs, collate
from stage1_follow_hidden import (delayed_initial_states, geometry_rows, run_hidden_follow,
                                  select_one, summarize, zero_base)
from stage1_model import LoopModel, ModelConfig


class HiddenFollowTests(unittest.TestCase):
    def test_single_node_swap_and_empty_denominator(self):
        mask = torch.tensor([[True, False, True], [False, False, False], [False, True, False]])
        seeds = torch.tensor([13, 14, 15])
        chosen = select_one(mask, seeds)
        self.assertEqual(chosen.sum(1).tolist(), [1, 0, 1])
        self.assertFalse((chosen & ~mask).any())
        self.assertTrue(torch.equal(chosen, select_one(mask.flip(0), seeds.flip(0)).flip(0)))
        empty = summarize([torch.zeros(11)], allow_empty=True)
        self.assertIsNone(empty["changed_accuracy"])
        self.assertIsNone(empty["max_abs_logit_change"])
        with self.assertRaises(ValueError):
            list(geometry_rows({("depth20", "FR", "H+0"): [np.array([[np.inf, 1., 0.]])]}, 1))

    def test_delayed_controls_and_matched_reference(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {}
            for split in ("test_id", "depth20"):
                prepare_split(root, split, 4, wide=True)
                data[split] = CachedGraphs(root, split, wide=True)
            graphs = data["test_id"][:]
            example = zero_base(graphs[0])
            self.assertTrue(np.all(example.distance[example.distance < 0] == -1))
            np.testing.assert_array_equal(example.distance[-1], graphs[0].distance[-1]-graphs[0].base)
            for arm in ("A", "C0", "C"):
                net = LoopModel(ModelConfig(arm=arm, d_model=8, n_heads=2, distance_head_type="classification"))
                snapshot = {k:v.clone() for k,v in net.state_dict().items()}
                x = collate([example]).inputs
                d, r, h = net.initial_state(x)
                for a, b, c in delayed_initial_states(net, x).values():
                    self.assertTrue(torch.equal(a, d) and torch.equal(b, r))
                    self.assertEqual(torch.equal(c, h), arm != "C")
                out = root / arm
                run_hidden_follow(net, data, "cpu", 3, out)
                with (out/"hidden-delay.csv").open(encoding="utf8") as f:
                    delay = list(csv.DictReader(f))
                self.assertEqual(len([r for r in delay if r["round"]=="H+0"]), 4)
                self.assertEqual(any(int(r["logit_changes"]) for r in delay), arm == "C")
                for k, v in net.state_dict().items():
                    self.assertTrue(torch.equal(snapshot[k], v))
                if arm == "C":
                    with (out/"hidden-swap.csv").open(encoding="utf8") as f:
                        self.assertEqual(len(list(csv.DictReader(f))), 16)
                    with (out/"hidden-single-swap.csv").open(encoding="utf8") as f:
                        singles = list(csv.DictReader(f))
                    self.assertEqual(len(singles), 16)
                    for row in singles:
                        self.assertEqual(int(row["no_eligible_graphs"]) + int(row["nodes"]), 4)
                        opposite = next(r for r in singles if r["mode"] == row["mode"] and
                                        r["split"] == row["split"] and r["donor_extra"] == row["receiver_extra"] and
                                        r["receiver_extra"] == row["donor_extra"])
                        self.assertEqual(opposite["nodes"], row["nodes"])
                    with (out/"hidden-dynamics.csv").open(encoding="utf8") as f:
                        geo = list(csv.DictReader(f))
                    for row in geo:
                        self.assertTrue(float(row["raw_norm_max"]) >= float(row["raw_norm_mean"]))
                        if row["round"] == "t1":
                            self.assertEqual(int(row["adjacent_cosine_n"]), 0)
                        if row["split"] == "test_id" and row["round"] == "H+50":
                            self.assertEqual(int(row["nodes"]), sum(len(e.neighbors)-1 for e in graphs[1::2]))
                            self.assertEqual(int(row["reference_nodes"]), sum(len(e.neighbors)-1 for e in graphs[::2]))
                    with self.assertRaises(ValueError):
                        run_hidden_follow(net, {"test_id":graphs, "depth20":graphs}, "cpu", 3, out)


if __name__ == "__main__":
    unittest.main()
