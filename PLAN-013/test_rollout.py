import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rollout import blank_input, build_model, donor_vectors, rollout, schedule, state_loss
from train import evaluate, read_batch


class HistoricalRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(101)
        cls.model, cls.tok = build_model()
        tok = cls.tok
        # [constant, leaf definition, second constant, second leaf, child, pad].
        y = torch.zeros((2, 6, 6), dtype=torch.long)
        y[..., 0] = tok.syntax_tok2idx["VARIABLE"]
        y[:, (0, 2), 0] = tok.syntax_tok2idx["VALUE"]
        y[..., 3] = torch.tensor([3, 3, 8, 8, 11, 23])
        y[:, -1, 0] = tok.syntax_tok2idx[tok.PAD]
        info = torch.full_like(y, -1)
        for p, d, operands in ((1, 0, (0,)), (3, 0, (2,)), (4, 1, (1, 3))):
            info[:, p, 0] = d
            for j, q in enumerate(operands):
                info[:, p, 2*j + 1] = q
        info[:, 4, 2] = 0
        # Legacy reduce_batch drops columns padded in every graph.
        cls.x, cls.y, cls.info = read_batch((y, info), slice(None), tok)

    def full_schedule(self, site):
        with patch("rollout.draw_batch_gate", return_value=True), \
                patch("rollout.sample_mask", side_effect=lambda mask, *_: mask):
            return schedule(self.y, self.info, 2, site, torch.Generator().manual_seed(1),
                            torch.Generator().manual_seed(7))

    def test_model_and_both_training_sites(self):
        cfg = self.model.model_config
        self.assertEqual((cfg.num_layers, cfg.num_heads, cfg.hidden_size, cfg.relpos_embed_size),
                         (2, 16, 128, 256))
        self.model.eval()
        for site in ("write", "read"):
            plan, dose = self.full_schedule(site)
            self.assertEqual(set(plan), {0, 1} if site == "write" else {1})
            received = []
            hook = self.model.register_forward_pre_hook(lambda module, args: received.append(args[0].clone()))
            try:
                _, _, counts = rollout(self.model, self.x, self.y, self.info, "B", 2, plan,
                                       training=True)
            finally:
                hook.remove()
            for boundary, event in plan.items():
                rows, pos = event.rows, event.positions
                self.assertTrue(torch.all(self.info[rows, pos, 0] == (boundary if site == "write" else 0)))
                self.assertTrue(torch.equal(received[boundary][rows, pos, 3], event.wanted))
                self.assertTrue(torch.all(event.wanted != self.y[rows, pos, 3]))
                self.assertEqual(event.donor_round, boundary + int(site == "write"))
            self.assertEqual(counts["changed_to_intended_wrong"], dose["applied_slots"])
            self.assertEqual(counts["before_matches_truth"], dose["applied_slots"] if site == "read" else 0)

    def test_continuous_prewrite_transplant_and_gradient(self):
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        event = self.full_schedule("write")[0][0]
        source = donor_vectors(self.model, self.x, event, chunk=1)
        self.assertFalse(source.requires_grad)
        self.assertTrue(self.model.training)
        originals, recipients = [], []
        def save_embedding(module, inputs, out):
            if out.requires_grad:
                out.retain_grad()
                originals.append(out)
        def save_recipient(module, inputs):
            if module.training:
                recipients.append(inputs[0].detach().clone())
        h1 = self.model.token_embedder.register_forward_hook(save_embedding)
        h2 = self.model.register_forward_pre_hook(save_recipient)
        try:
            loss, _, _ = rollout(self.model, self.x, self.y, self.info, "D", 2,
                                 {0: event}, training=True, donor_chunk=1)
            loss.backward()
        finally:
            h1.remove()
            h2.remove()
        self.assertEqual(len(originals), 1)
        torch.testing.assert_close(recipients[0][event.rows, event.positions], source)
        self.assertTrue((originals[0].grad[event.rows, event.positions] == 0).all())
        self.assertGreater(float(originals[0].grad.abs().sum()), 0)

    def test_read_and_write_share_only_the_batch_gate_timeline(self):
        schedules = {}
        for site in ("write", "read"):
            gates, slots = torch.Generator().manual_seed(12), torch.Generator().manual_seed(23)
            schedules[site] = [schedule(self.y, self.info, 2, site, gates, slots)[1] for _ in range(256)]
        write, read = schedules["write"], schedules["read"]
        self.assertEqual([c["gate_on_batches"] for c in write], [c["gate_on_batches"] for c in read])
        self.assertGreater(sum(c["gate_on_batches"] for c in write), 1)
        self.assertGreater(sum(c["candidate_slots"] for c in write), sum(c["candidate_slots"] for c in read))

    def test_clean_training_objectives_match_reference(self):
        from experiments.model import LitRecurrentTransformerModel
        self.model.eval()
        x, y, info = self.x, self.y, self.info
        self.assertEqual(x.shape[1], 5)
        self.assertTrue(torch.equal(x, blank_input(y, self.tok)))
        states, _, _ = LitRecurrentTransformerModel.get_teacher_batch_with_depth(
            SimpleNamespace(model_config=self.model.model_config), x, y, info[..., 0])
        heads = self.model(states[:-1].flatten(0, 1))
        direct_ab = state_loss(heads, states[1:].flatten(0, 1))
        actual_ab, _, _ = rollout(self.model, x, y, info, "A", 2, {}, training=True)
        torch.testing.assert_close(actual_ab, direct_ab)
        h = self.model.token_embedder(x)
        direct_cd = 0.
        for expected in states[1:]:
            h, heads = self.model(h, True)
            direct_cd = direct_cd + state_loss(heads, expected)
        actual_cd, _, _ = rollout(self.model, x, y, info, "C", 2, {}, training=True)
        torch.testing.assert_close(actual_cd, direct_cd)

    def test_dropout_and_gradients_match_without_events(self):
        self.model.train()
        for pair in ("AB", "CD"):
            snapshots = []
            for group in pair:
                torch.manual_seed(23)
                self.model.zero_grad(set_to_none=True)
                loss, pred, counts = rollout(self.model, self.x, self.y, self.info,
                                              group, 2, {}, training=True)
                loss.backward()
                snapshots.append((loss.detach(), pred, self.model.output_layers[3].weight.grad.clone(),
                                  torch.get_rng_state()))
                self.assertFalse(counts)
            for first, second in zip(*snapshots):
                self.assertTrue(torch.equal(first, second))

    def test_curve_denominators_use_each_graphs_budget(self):
        # Graph 1 finishes after its first pass, graph 2 after the second.
        info = self.info.clone()
        info[0, 4, 0] = 0
        data = (self.y, info)
        self.model.eval()
        scores = evaluate(self.model, data, self.tok, SimpleNamespace(group="A", eval_batch=2),
                          max_rounds=36, device=torch.device("cpu"))
        curve = scores["progress_to_final_values"]
        self.assertEqual((curve[1]["graphs"], curve[1]["nodes"]), (2, 6))
        self.assertEqual((curve[2]["graphs"], curve[2]["nodes"]), (1, 3))
        self.assertEqual(scores["graphs"], 2)
        self.assertEqual(scores["rounds_histogram"], {1: 1, 2: 1})
        graph_scores = [evaluate(self.model, (self.y[i:i+1], info[i:i+1]), self.tok,
                                 SimpleNamespace(group="A", eval_batch=1), 36, "cpu")
                        for i in range(2)]
        for key in ("value_correct", "graph_values_correct", "full_sequence_correct"):
            self.assertEqual(scores[key], sum(s[key] for s in graph_scores))


if __name__ == "__main__":
    unittest.main()
