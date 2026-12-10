"""Protocol checks without training weights or performing optimizer steps."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import stage1_followup as pipeline
import stage1_train as train
from stage1_data import collate, make_example, prepare_split
from stage1_model import LoopModel, ModelConfig
from stage1_follow_report import trajectories
from stage1_frozen_rollout import collect_batch
from collections import Counter, defaultdict


class FollowupTests(unittest.TestCase):
    def test_missing_receipt_and_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch("sys.argv", ["follow", "train", "--root", str(root)]), \
                    patch.object(pipeline, "train_controls") as train_controls:
                with self.assertRaises(FileNotFoundError):
                    pipeline.main()
                train_controls.assert_not_called()
            pipeline.write(root / "frozen-pass.json", {"passed": True})
            with self.assertRaises(FileNotFoundError):
                pipeline.require_pass(root)
            self.assertEqual(set(pipeline.CONTROLS), {(c, s) for c in ("A-cls", "C-cls") for s in (42, 1234)})

    def test_old_replay_and_rejection(self):
        rows = pipeline.read(pipeline.HIST / "rollout.csv")
        for c, seed in pipeline.CASES:
            group = [r for r in rows if r["cell"] == c and int(r["seed"]) == seed]
            sparse = next(r for r in group if r["split"] == "sparse" and r["axis"] == "terminal")
            group.extend(dict(sparse, axis="extra", index=str(i)) for i in range(1, 51))
            pipeline.verify_rollout(group, c, seed, True)
            group[0] = dict(group[0], fr_hits="-1")
            with self.assertRaises(ValueError):
                pipeline.verify_rollout(group, c, seed, True)
            with self.assertRaises(ValueError):
                pipeline.verify_rollout(group[:-1], c, seed, False)

    def test_selection_and_step_logging_with_mock_updates(self):
        self.assertFalse(train.eligible_checkpoint(1562, 1563))
        self.assertTrue(train.eligible_checkpoint(1563, 1563))
        self.assertTrue(train.eligible_checkpoint(1, 1))
        self.assertFalse(train.eligible_checkpoint(6250, 0, tf_only=True))
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            for name in ("train", "val_id"):
                prepare_split(root, name, 2, wide=True)
            cfg = ModelConfig(arm="C", distance_head_type="classification", d_model=8, n_heads=2)

            def fake_update(model, batch, optimizer, scheduler, slack, *, teacher_prob, diagnostics, **kwargs):
                self.assertEqual(teacher_prob, 1.)
                diagnostics.update(teacher_probability=teacher_prob, teacher_graph_rounds=12,
                                   graph_rounds=12, clip_limit=1.)
                return .25, 2.

            with patch.object(train, "train_update", side_effect=fake_update):
                train.fit(root, root / "log", cfg, 42, 2, 2, .001, "cpu", tf_only=True)
            saved = torch.load(root / "log/last.pt", map_location="cpu", weights_only=True)
            self.assertTrue(saved["tf_only"])
            self.assertFalse(saved["optimizer"]["state"])
            self.assertFalse((root / "log/best_id.pt").exists())
            self.assertFalse((root / "log/warmup.pt").exists())
            steps = list(pipeline.jsonl(root / "log/steps.jsonl"))
            self.assertEqual([r["step"] for r in steps], [1, 2])
            self.assertTrue(all(r["clipped"] and r["teacher_probability"] == 1 for r in steps))
            self.assertTrue(all("val_id_tf" in r and not r["best_updated"]
                                for r in pipeline.jsonl(root / "log/training.jsonl")))

    @torch.inference_mode()
    def test_terminal_tf_matches_rollout(self):
        graph = [make_example("val_id", 2_000_000+i) for i in range(3)]
        batch = collate(graph)
        for arm in ("A", "C"):
            model = LoopModel(ModelConfig(arm=arm, distance_head_type="classification",
                                           d_model=8, n_heads=2)).eval()
            counts = defaultdict(Counter)
            collect_batch(model, graph, "cpu", 0, counts)
            for forced, prefix in ((True, "tf"), (False, "fr")):
                s = train.terminal_counts(model, batch, forced=forced)
                self.assertEqual(int(s[0]), counts["terminal", "H", "all"][prefix+"_hits"])

    def test_low5_trajectory_bins(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            row = dict(split="test_id", mode="fields", node=2, graph_seed=1, delta=-5, window=5,
                       initial_node_ok=1, fields_changed=1)
            pipeline.write_csv(root / "injection-cases.csv", [row], [])
            pipeline.write_csv(root / "injection-rounds.csv", [
                dict(row, R=t, true_distance=10, injected_branch_reached=int(t != 2),
                     injected_branch_distance=x, node_ok=int(t==5), clean_node_ok=1, downstream_new=0)
                for t, x in enumerate((5, 0, 7, 11, 10), 1)], [])
            stats, tops = trajectories(root)
            self.assertEqual(tops[0][2], "-5 → -5 → U → -3 → 1 → 0")
            self.assertEqual([r["hits"] for r in stats], [0, 0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
