import unittest
from dataclasses import replace

import torch

from loop_grid.config import load_config
from loop_grid.corruption import plan_swap
from loop_grid.model import LoopModel
from loop_grid.run import DEFAULT_CONFIG, stream, supervised_loss, swap_counts, train_cell
from loop_grid.task import Graph, oracle, sample_graph


class LoopGridTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(DEFAULT_CONFIG)
        self.task = replace(self.cfg.task, depth=2, layer_width=2, hold_rounds=1)
        self.model_cfg = replace(self.cfg.model, hidden_size=16, num_heads=2)
        self.graph = sample_graph(self.task, 8, stream(11, "cpu"))
        self.targets = oracle(self.graph, self.task)

    def test_oracle_and_hold(self):
        g = Graph(torch.tensor([[[6, 6], [6, 6], [0, 1], [1, 0], [2, 3], [3, 2]]]),
                  torch.tensor([[[3, 3], [3, 3], [2, 0], [0, 0], [0, 1], [2, 2]]]),
                  torch.tensor([[1, 4] + [self.task.empty] * 4]), torch.tensor([0, 0, 1, 1, 2, 2]))
        first = [1, 4, 3, 1, self.task.empty, self.task.empty]
        final = [1, 4, 3, 1, 2, 3]
        self.assertEqual(oracle(g, self.task)[:, 0].tolist(), [first, final, final])
        edges = self.graph.parents[:, self.graph.layer > 0]
        self.assertTrue((edges[..., 0] != edges[..., 1]).all())
        expected_layers = self.graph.layer[self.graph.layer > 0] - 1
        self.assertTrue((self.graph.layer[edges] == expected_layers[:, None]).all())

    def test_supervision_mask(self):
        logits = torch.randn(*self.targets.shape, self.task.empty + 1)
        modified = logits.clone()
        modified[..., 0] += self.targets.eq(self.task.empty) * 20
        cfg = replace(self.cfg, task=self.task)
        cfg_resolved = replace(cfg, training=replace(cfg.training, supervision="resolved"))
        a = supervised_loss(logits, self.targets, self.graph, cfg_resolved)
        b = supervised_loss(modified, self.targets, self.graph, cfg_resolved)
        torch.testing.assert_close(a, b)
        self.assertNotEqual(supervised_loss(logits, self.targets, self.graph, cfg).item(),
                            supervised_loss(modified, self.targets, self.graph, cfg).item())

    def test_actual_next_input_for_each_channel(self):
        for channel, width, teacher in (("discrete", "full", False), ("discrete", "full", True),
                                       ("continuous", "full", False), ("continuous", 3, False)):
            with self.subTest(channel=channel, width=width, teacher=teacher):
                model = LoopModel(self.task, replace(self.model_cfg, continuous_carry_size=width))
                inputs, writes = [], []
                model.encoder.register_forward_pre_hook(lambda m, a: inputs.append(a[0]))
                model.readout.register_forward_pre_hook(lambda m, a: writes.append(a[0]))
                targets = self.targets if teacher else None
                logits = model(self.graph, 2, channel, teacher_targets=targets)
                carry = writes[0]
                if channel == "discrete":
                    ids = self.targets[0] if teacher else logits[0].argmax(-1)
                    carry = model.value(ids)
                if width == 3:
                    self.assertEqual(torch.count_nonzero(carry[..., 3:]).item(), 0)
                carry = torch.where(self.graph.layer[:, None] == 0, model.value(self.graph.initial), carry)
                torch.testing.assert_close(inputs[1], model.anchor(self.graph) + carry)
                if teacher:
                    model.eval()
                    with self.assertRaises(ValueError):
                        model(self.graph, 2, channel, teacher_targets=targets)

    def test_gradient_from_second_round_to_first_write(self):
        for channel, gradient, linked in (("discrete", "full", False), ("continuous", "detach", False),
                                          ("continuous", "full", True)):
            with self.subTest(channel=channel, gradient=gradient):
                model = LoopModel(self.task, replace(self.model_cfg, continuous_gradient=gradient))
                writes = []
                model.readout.register_forward_pre_hook(lambda m, a: writes.append(a[0]))
                logits = model(self.graph, 2, channel)
                last_loss = logits[-1, :, self.graph.layer > 0].square().mean()
                first, last = torch.autograd.grad(last_loss, writes, allow_unused=True)
                self.assertEqual(first is not None and first.abs().sum().item() > 0, linked)
                self.assertGreater(last.abs().sum().item(), 0)

    def test_donor_scope_and_spoiled_denominator(self):
        cfg = replace(self.cfg.corruption, after_round=2, slot_rate=1.0, scope="frontier")
        swap = plan_swap(self.graph, self.targets, cfg, stream(3, "cpu"))
        self.assertTrue((swap.requested == (self.graph.layer == 2)).all())
        self.assertGreater(swap.applied.sum().item(), 0)
        truth = self.targets[1]
        changed = swap.replace(truth)
        self.assertTrue(((changed != truth) == swap.applied).all())
        vector = torch.stack((truth.float(), -truth.float()), dim=-1).requires_grad_()
        inserted = swap.replace(vector)
        torch.testing.assert_close(inserted[..., 0], changed.float())
        inserted.sum().backward()
        self.assertTrue((vector.grad == (~swap.applied).unsqueeze(-1)).all())
        counts = swap_counts(self.targets, self.targets, swap)
        self.assertEqual(counts["repaired_next"], counts["applied"])
        self.assertEqual(counts["spoiled"], counts["applied"])
        constant = torch.zeros_like(self.targets)
        self.assertEqual(swap_counts(constant, self.targets, swap)["changed"], 0)
        no_donor = plan_swap(self.graph, constant, cfg, stream(3, "cpu"))
        self.assertTrue(no_donor.requested.any())
        self.assertFalse(no_donor.applied.any())

    def test_injection_at_configured_boundary(self):
        swap_cfg = replace(self.cfg.corruption, after_round=2, slot_rate=1.0)
        swap = plan_swap(self.graph, self.targets, swap_cfg, stream(3, "cpu"))
        for channel in ("discrete", "continuous"):
            model = LoopModel(self.task, self.model_cfg).eval()
            inputs, writes = [], []
            model.encoder.register_forward_pre_hook(lambda m, a: inputs.append(a[0]))
            model.readout.register_forward_pre_hook(lambda m, a: writes.append(a[0]))
            clean = model(self.graph, 3, channel)
            inserted = model(self.graph, 3, channel, swap)
            torch.testing.assert_close(clean[:2], inserted[:2])
            source = self.graph.layer[:, None] == 0
            carry = (model.value(swap.replace(clean[1].argmax(-1))) if channel == "discrete"
                     else swap.replace(writes[1]))
            expected = model.anchor(self.graph) + torch.where(source, model.value(self.graph.initial), carry)
            torch.testing.assert_close(inputs[-1], expected)

    def test_zero_rate_matches_normal_update(self):
        cfg = replace(self.cfg, task=self.task, model=replace(self.model_cfg, dropout=0.1),
                      training=replace(self.cfg.training, steps=1, batch_size=4),
                      corruption=replace(self.cfg.corruption, slot_rate=0))
        for channel in ("discrete", "continuous"):
            normal, _ = train_cell(cfg, channel, "normal", "cpu")
            correction, stats = train_cell(cfg, channel, "self_correction", "cpu")
            self.assertEqual(stats["events"]["applied"], 0)
            for a, b in zip(normal.parameters(), correction.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
