"""Deterministic event accounting and release-denominator replay."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from stage1_data import SEED_START, make_example, with_wide_base
from stage1_follow_rollout import count_episode, episodes, recovery_summary, run_rollout_follow
from stage1_frozen_rollout import run_rollout
from stage1_model import LoopModel, ModelConfig


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def events_for(truth, guesses, reaches):
    h = len(truth)
    end = len(guesses)
    distances = np.column_stack(([0] * (h+1), [-1, *truth]))
    ex = SimpleNamespace(depth=h, neighbors=np.zeros((2, 1)), seed=1, source=0, base=0, distance=distances)
    target = np.array(truth + [truth[-1]] * (end-h))
    guesses, reaches = np.array(guesses), np.array(reaches, dtype=bool)
    correct = ((target >= 0) == reaches) & (~reaches | (guesses == target))
    # Mark the source as wrong as well; it must never contribute a segment.
    trace = [np.column_stack((np.zeros_like(a), a)) for a in (guesses, reaches, correct, (~correct).astype(int))]
    return list(episodes("sparse", ex, trace, end))


class Graphs(list):
    def __init__(self, split):
        super().__init__(with_wide_base(make_example(split, SEED_START[split] + i), split) for i in range(3))
        self.split = split


class FollowTest(unittest.TestCase):
    def test_first_relapse_and_censoring(self):
        events = events_for([9, 8, 8, 8, 7], [8, 8, 9, 8, 8, 7, 8], [1]*7)
        self.assertEqual([e["start_round"] for e in events], [1, 3, 5, 7])
        self.assertEqual([e["recovered_at"] for e in events], [2, 4, 6, None])
        self.assertEqual([e["next_error"] for e in events], [3, 5, 7, None])
        self.assertEqual(events[0]["change"], "truth_only")
        self.assertEqual(events[1]["change"], "model_only")
        self.assertEqual(events[2]["post_true_d"], 7)
        totals = defaultdict(Counter)
        for item in events:
            count_episode(totals, item)
        grouped = {(r["window"], r["phase"], r["kind"]): r for r in recovery_summary("sparse", totals)
                   if r["direction"] == "all"}
        h = grouped["H", "through_H", "relapse"]
        self.assertEqual((h["episodes"], h["observable"], h["recovered"], h["relapsed"]), (2, 1, 1, 1))
        self.assertEqual(grouped["end", "through_H", "relapse"]["recovered"], 2)
        self.assertIsNone(grouped["end", "post_H", "relapse"]["recovery_rate"])

    def test_onset_and_step_distinct_and_unreachable_mask(self):
        item, = events_for([9, 8, 7], [7, 6, 7], [1]*3)
        self.assertEqual(item["onset_change"], "truth_only")
        self.assertEqual(item["change"], "both_changed")
        item, = events_for([-1, -1], [6, 7], [1, 0])
        self.assertEqual(item["change"], "model_only")
        self.assertEqual(item["post_pred_d"], 7)
        self.assertIsNone(item["post_true_d"])
        self.assertEqual((item["pre_pred_reach"], item["post_pred_reach"]), (1, 0))

    def test_native_agreement_with_original_and_extra_windows(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(5)
        model = LoopModel(ModelConfig(arm="C", d_model=16, n_heads=2, distance_head_type="classification"))
        splits = {name: Graphs(name) for name in SEED_START if name != "train"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_rollout_follow(model, splits, "cpu", 2, root)
            self.assertTrue((root / "recovery.md").is_file())
            roll = read(root / "follow-rollout.csv")
            rec = read(root / "recovery-summary.csv")
            for name, graphs in splits.items():
                previous = run_rollout(model, graphs, "cpu", 2, root / name)
                for axis in ("overall", "terminal"):
                    self.assertEqual(result[name][axis], dict(split=name, **previous[axis]))
                extras = [r for r in roll if r["split"] == name and r["axis"] == "extra"]
                self.assertEqual(len(extras), 50 if name in ("sparse", "test_id", "depth20") else 0)
                first, = [r for r in rec if r["split"] == name and r["window"] == "H"
                          and r["kind"] == "first" and r["direction"] == "all"]
                legacy, = [r for r in read(root / name / "recovery.csv")
                           if r["phase"] == "through_H" and r["direction"] == "all"]
                self.assertEqual(first["episodes"], legacy["first_errors"])
                self.assertEqual(first["recovered"], legacy["recovered_by_H"])
                self.assertEqual(first["observable"], legacy["observed_to_H"])


if __name__ == "__main__":
    unittest.main()
