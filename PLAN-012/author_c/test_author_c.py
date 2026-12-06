import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from author_c.graph_data import BellmanFord
from author_c.graph_models import color_step, ford_step, make_model
from beyond_tasks import run as sequence_run
from graph_tasks.model import ModelConfig


class AuthorC(unittest.TestCase):
    def test_mr_schedule_starts_at_full_length_and_preserves_old_defaults(self):
        base = ["run.py", "train", "--task", "fsc-s16-f8-a100"]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "ckpt"
            cli = base + ["--output", str(output)]
            for source, expected in [("authors", (100000, 64, 1e-4)), ("plan012", (12000, 32, 3e-4))]:
                with patch.object(sys, "argv", cli + ["--task-source", source]), \
                     patch.object(sequence_run, "train", return_value={}) as train, patch("builtins.print"):
                    sequence_run.main()
                    args = train.call_args.args[0]
                    self.assertEqual((args.steps, args.batch_size, args.lr), expected)

            lrs = []
            def record_update(optimizer):
                lrs.append(optimizer.param_groups[0]["lr"])

            cli += ["--task-source", "authors", "--steps", "6", "--batch-size", "2",
                    "--width", "8", "--layers", "1", "--max-length", "4", "--curriculum-every", "2"]
            with patch.object(sys, "argv", cli), patch.object(torch.optim.AdamW, "step", record_update), \
                 patch("builtins.print"):
                sequence_run.main()
            # First two updates use cap 3; the four cap-4 updates span one cosine decay.
            expected = [1e-4, 1e-4] + [1e-4 * (1 + math.cos(math.pi * k / 4)) / 2 for k in range(4)]
            np.testing.assert_allclose(lrs, expected)
            saved = torch.load(output / "model.pt", weights_only=True)
            self.assertEqual(saved["summary"]["lr_after_training"], 0)
            self.assertEqual(saved["settings"]["grad_clip_norm"], 1)

    def test_clrs_splits_and_final_trace(self):
        root = Path(__file__).with_name("clrs30")
        for split, b, n in [("train", 1000, 16), ("val", 32, 16), ("test", 32, 64)]:
            data = BellmanFord(root, split)
            self.assertEqual(len(data), b)
            a = data.fields
            self.assertEqual(a["weights"].shape, (b, n, n))
            final = a["lengths"].long() - 1
            idx = torch.arange(b)
            torch.testing.assert_close(a["pi"][idx, final], a["parent"])
            self.assertTrue((a["reached"][:, 0].sum(1) == 1).all())
            self.assertTrue(a["reached"][idx, 0, a["source"].long()].all())
            torch.testing.assert_close(a["pi"][:, 0], torch.arange(n, dtype=torch.int16).expand(b, n))

    def test_ford_forward_sees_only_problem_and_gradient_crosses_round(self):
        data = BellmanFord(Path(__file__).with_name("clrs30"), "val").batch([1, 2], "cpu")
        model = make_model("bellman-ford", ModelConfig(width=8, heads=2))
        seen = []
        hook = model.out_norm.register_forward_hook(lambda _, inputs, out: seen.append(out))
        answer = model({k: data[k] for k in ("source", "weights")}, 3)[0][-1]
        hook.remove()
        p = answer.argmax(-1, keepdim=True)
        self.assertGreater(torch.autograd.grad(answer.gather(-1, p).sum(), seen[0])[0].norm().item(), 0)
        loss, match = ford_step(model, data, 3)
        self.assertTrue(loss.isfinite())
        self.assertEqual(match.shape, data["parent"].shape)

    def test_coloring_permutation_equivalent_and_edge_conflicts(self):
        adj = torch.tensor([[[0,1,1],[1,0,1],[1,1,0]]], dtype=torch.bool)
        priority = torch.zeros(1, 3)

        class Predictions:
            def __init__(self, assignment):
                self.assignment = torch.tensor(assignment)

            def __call__(self, graph, rounds, channel):
                assert channel == "continuous" and not graph.fixed.any()
                assert (graph.initial == 3).all()
                logits = torch.nn.functional.one_hot(self.assignment, 3).float() * 2
                return logits.view(1,1,3,3).expand(rounds,-1,-1,-1)

        for colors, solved in [([0,1,2], True), ([2,0,1], True), ([1,1,2], False)]:
            loss, match = color_step(Predictions(colors), {"weights": adj}, 2, priority)
            self.assertEqual(bool(match), solved)
            probs = (torch.eye(3)[colors] * 2).softmax(-1).numpy()
            expected = -np.log([1 - probs[u] @ probs[v] for u,v in [(0,1),(0,2),(1,2)]]).mean()
            self.assertAlmostEqual(loss.item(), float(expected * 1.95), places=5)
