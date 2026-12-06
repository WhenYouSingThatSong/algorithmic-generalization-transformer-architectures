import unittest

import torch
from torch.nn import functional as F

from beyond_tasks import PRESETS, fsc, kg, make_world, polynomial
from beyond_tasks.model import BeyondLoop, ModelConfig
from beyond_tasks.tasks import Batch
from beyond_tasks.intervention import MRExchange, candidate_pairs, continuations
from beyond_tasks.probe import three_endpoint_batch, outcomes


class BeyondTests(unittest.TestCase):
    def test_native_readout_requires_both_halves_and_preserves_clean_graph(self):
        from torch.nn import Identity
        q = Batch(torch.tensor([[1, 3, 4], [2, 2, 2]]), torch.tensor([3, 3]),
                  torch.tensor([[1, 4, 6], [2, 5, 0]]))
        pool, _ = candidate_pairs(make_world("poly-11", 1), q, 1, three=True)
        state = torch.zeros(2, 4, 11)
        state[0, 1, 4] = state[1, 1, 3] = 1
        def select():
            event = MRExchange(q, 1, "prefix_pos", 1, pool, 1., torch.Generator().manual_seed(9),
                               require_decoded=True)
            return event, event.apply(state, q.lengths, Identity())
        event, unchanged = select()
        self.assertEqual(event.counts["available"], 0)
        torch.testing.assert_close(state, unchanged)
        state[1, 1, 5] = 2
        event, changed = select()
        self.assertEqual(event.rows.tolist(), [0, 1])
        self.assertEqual(changed[:, 1].argmax(-1).tolist(), [5, 4])
        self.assertEqual(state[:, 1].argmax(-1).tolist(), [4, 5])

    def test_oracle_exchange_still_applies_with_identical_wrong_native_predictions(self):
        q = Batch(torch.tensor([[1, 3, 4], [2, 2, 2]]), torch.tensor([3, 3]),
                  torch.tensor([[1, 4, 6], [2, 5, 0]]))
        pool, _ = candidate_pairs(make_world("poly-11", 1), q, 1)
        state = torch.arange(2 * 4 * 11.).reshape(2, 4, 11)
        event = MRExchange(q, 1, "prefix_pos", 1, pool, 1., torch.Generator().manual_seed(9),
                           require_decoded=False, observe_readout=True)
        written = event.apply(state, q.lengths, torch.zeros_like)
        self.assertEqual(event.counts["applied"], 2)
        for key in ("readout_different", "recipient_readout_correct", "donor_readout_correct"):
            self.assertEqual(event.counts[key], 0)
        torch.testing.assert_close(written[:, 1], state[:, 1].flip(0))

    def test_matched_and_fixed_budgets_protect_completed_examples(self):
        world = make_world("poly-11", 1)
        q = world.sample(torch.tensor([3, 3, 5, 5]), torch.Generator().manual_seed(6))
        pool = ~torch.eye(4, dtype=torch.bool)
        pool &= q.lengths[:, None] == q.lengths
        model = BeyondLoop(world.symbols, ModelConfig("mr", 16, 2, 1))
        def event(probability):
            return MRExchange(q, 1, "eq", 3, pool, probability, torch.Generator().manual_seed(8))
        normal = model(q.tokens, q.lengths)
        idle, writes = model(q.tokens, q.lengths, intervention=event(0.), return_states=True)
        torch.testing.assert_close(idle, normal, rtol=0, atol=0)
        torch.testing.assert_close(writes[2, :2], writes[-1, :2], rtol=0, atol=0)
        matched = event(1.)
        dirty = model(q.tokens, q.lengths, intervention=matched)
        self.assertEqual(matched.rows.tolist(), [2, 3])
        torch.testing.assert_close(dirty[:2], normal[:2], rtol=0, atol=0)
        fixed = event(1.)
        model(q.tokens, q.lengths, rounds=4, intervention=fixed)
        self.assertEqual(fixed.rows.tolist(), [0, 1, 2, 3])

    def test_detached_donor_preserves_other_slots(self):
        world = make_world("poly-11", 1)
        q = world.sample(torch.tensor([4, 4]), torch.Generator().manual_seed(4))
        mask = torch.tensor([[False, True], [False, False]])
        e = MRExchange(q, 1, "prefix_pos", 1, mask, 1., torch.Generator().manual_seed(1), position=2)
        state = torch.randn(2, 5, 3, requires_grad=True)
        out = e.apply(state, q.lengths, None)
        torch.testing.assert_close(out[0, 2], state[1, 2])
        out[0].sum().backward()
        self.assertEqual(state.grad[0, 2].abs().sum(), 0)
        self.assertEqual(state.grad[1].abs().sum(), 0)
        self.assertTrue((state.grad[0, 1] == 1).all())

    def test_three_distinct_endpoints_and_other(self):
        w = make_world("poly-11", 1)
        q = Batch(torch.tensor([[1, 3, 4], [2, 2, 2]]), torch.tensor([3, 3]),
                  torch.tensor([[1, 4, 6], [2, 5, 0]]))
        cf, legal = continuations(w, q, 1, torch.tensor([0]), torch.tensor([1]))
        self.assertEqual(cf.item(), 10)
        self.assertTrue(legal.item())
        pools, _ = candidate_pairs(w, q, 1, three=True)
        self.assertTrue(pools[0, 1])
        goals = torch.tensor([[6, 0, 10]]).repeat(4, 1)
        new = torch.nn.functional.one_hot(torch.tensor([6, 0, 10, 2]), 11).float()
        result = outcomes(torch.zeros_like(new), new, goals, torch.ones(4, dtype=torch.bool))
        self.assertEqual([result[k] for k in ("recipient", "donor", "counterfactual", "other")], [1]*4)

    def test_sparse_invalid_and_composite_collisions_are_excluded(self):
        w = make_world("poly-30", 1)
        q = Batch(torch.tensor([[0, 1, 5], [3, 2, 5]]), torch.tensor([3, 3]),
                  torch.tensor([[0, 1, 6], [3, 7, 6]]))
        candidates, counts = candidate_pairs(w, q, 1)
        self.assertFalse(candidates.any())
        self.assertEqual(counts["coalesced_pairs"], 2)
        from beyond_tasks.tasks import World
        # Each state permits only its own relation, both underlying maps are identity.
        w = World(torch.tensor([[0, 0], [1, 1]]), torch.tensor([[0], [1]]), 2)
        q = Batch(torch.tensor([[0, 2, 2], [1, 3, 3]]), torch.tensor([3, 3]),
                  torch.tensor([[0, 0, 0], [1, 1, 1]]))
        candidates, counts = candidate_pairs(w, q, 1)
        self.assertFalse(candidates.any())
        self.assertEqual(counts["illegal_suffix_pairs"], 2)
        sample, _, counts = three_endpoint_batch(w, 3, 1, 4, torch.Generator().manual_seed(2))
        self.assertIsNone(sample)
        self.assertEqual(counts["used"], 0)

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
