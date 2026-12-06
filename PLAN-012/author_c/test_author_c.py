import unittest
from pathlib import Path

import numpy as np
import torch

from author_c.graph_data import BellmanFord
from author_c.graph_models import color_step, ford_step, make_model
from graph_tasks.model import ModelConfig


class AuthorC(unittest.TestCase):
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
