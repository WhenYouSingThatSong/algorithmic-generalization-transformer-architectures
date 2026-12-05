import unittest

import torch
from torch.nn import functional as F

from beyond_tasks import PRESETS, fsc, kg, make_world, polynomial
from beyond_tasks.model import BeyondLoop, ModelConfig


class BeyondTests(unittest.TestCase):
    def test_all_paper_presets_and_answer_traces(self):
        self.assertEqual((len(polynomial.PRESETS), len(fsc.PRESETS), len(kg.PRESETS)), (8, 8, 6))
        lengths = torch.tensor([2, 4, 9])
        for name in PRESETS:
            with self.subTest(name=name):
                world = make_world(name, 42)
                states, operators = world.transitions.shape
                if name in polynomial.PRESETS:
                    modulus, = polynomial.PRESETS[name]
                    expected = [[(s * x + 1) % modulus for x in range(1, modulus)] for s in range(modulus)]
                    self.assertEqual(world.transitions.tolist(), expected)
                else:
                    ranks = [column.unique().numel() for column in world.transitions.T]
                    if name in kg.PRESETS:
                        _, relations, degree = kg.PRESETS[name]
                        self.assertEqual((states, operators), (100, relations))
                        self.assertEqual(ranks, [states] * relations)
                        self.assertTrue(all(row.unique().numel() == degree for row in world.allowed))
                    else:
                        s, f, alpha = fsc.PRESETS[name]
                        self.assertEqual((states, operators), (s, f))
                        self.assertEqual(ranks.count(s), int(f * alpha))
                batch = world.sample(lengths, torch.Generator().manual_seed(17))
                for row, length in enumerate(lengths.tolist()):
                    state = batch.tokens[row, 0].item()
                    for t in range(1, length):
                        token = batch.tokens[row, t].item()
                        op = token - world.operator_offset
                        self.assertIn(op, world.allowed[state].tolist())
                        state = world.transitions[state, op].item()
                        self.assertEqual(state, batch.trace[row, t].item())
                    self.assertEqual(state, batch.answers[row].item())
                    self.assertTrue((batch.tokens[row, length:] == world.symbols).all())
                    self.assertTrue((batch.trace[row, length:] == -1).all())

    def test_mixed_lengths_match_individual_forwards_and_backpropagate(self):
        world = make_world("kg-r10-d5", 9)
        batch = world.sample(torch.tensor([2, 5]), torch.Generator().manual_seed(31))
        for mode in ("mr", "dr"):
            model = BeyondLoop(world.symbols, ModelConfig(mode, 16, 2, 2))
            self.assertEqual(model.readout.weight is model.embedding.weight, mode == "dr")
            rounds = None if mode == "mr" else 3
            writes = []
            hook = model.blocks[-1].register_forward_hook(lambda module, args, out: writes.append(out))
            logits = model(batch.tokens, batch.lengths, rounds)
            hook.remove()
            self.assertEqual(len(writes), 5 if mode == "mr" else 3)
            gradient, = torch.autograd.grad(F.cross_entropy(logits, batch.answers), writes[0])
            self.assertGreater(gradient.abs().sum().item(), 0)
            for i, n in enumerate(batch.lengths.tolist()):
                single = model(batch.tokens[i:i + 1, :n], batch.lengths[i:i + 1], rounds)
                torch.testing.assert_close(single[0], logits[i])

    def test_future_tokens_and_dr_padding_keys_are_invisible(self):
        tokens = torch.tensor([[0, 3, 4, 1], [0, 3, 6, 2]])
        for mode in ("mr", "dr"):
            model = BeyondLoop(9, ModelConfig(mode, 16, 2, 2))
            writes = []
            hook = model.blocks[-1].register_forward_hook(lambda module, args, out: writes.append(out))
            model(tokens, torch.tensor([4, 4]), 3)
            hook.remove()
            for write in writes:
                torch.testing.assert_close(write[0, :2], write[1, :2])
            if mode == "dr":
                # Rows agree at real positions and disagree at all masked input slots.
                pred = model(tokens, torch.tensor([2, 2]), 3)
                torch.testing.assert_close(pred[0], pred[1])
