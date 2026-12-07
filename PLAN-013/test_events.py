import unittest

import torch

from events import (counterfactual_edits, counterfactual_sources, donor_rounds,
                    draw_batch_gate, read_candidates, sample_mask, site_candidates)


def annotated_case(literals, equations):
    """Real dataset row layout: depth, operand, op, operand, op, operand."""
    size = len(literals) + len(equations) + 1
    info = torch.full((size, 6), -1, dtype=torch.long)
    raw = torch.zeros((size, 6), dtype=torch.long)
    raw[:, 3] = 24  # EMPTY
    raw[:len(literals), 3] = torch.tensor(literals)
    for out, (depth, args) in enumerate(equations, len(literals)):
        info[out, 0] = depth
        for j, arg in enumerate(args):
            info[out, 2*j+1] = arg
            if j:
                info[out, 2*j] = 0  # ADD
    return raw, info


def solve(raw, info):
    values = raw[:, 3].tolist()
    for p in torch.argsort(info[:, 0]).tolist():
        if info[p, 0] >= 0:
            values[p] = sum(values[arg] for arg in info[p, 1::2] if arg >= 0) % 23
    return values


class ReadEventsTest(unittest.TestCase):
    def setUp(self):
        # Definitions 2,3 are leaves, 4=2+3, 5=3, 6=2+4, 7=4+5, 8=6+4.
        self.x, self.info = annotated_case([17, 21], [
            (0, [0]), (0, [1]), (1, [2, 3]), (1, [3]), (2, [2, 4]),
            (2, [4, 5]), (3, [6, 4])])

    def test_read_before_use(self):
        def selected(depth):
            return read_candidates(self.info[None], depth)[0].nonzero().flatten().tolist()
        self.assertEqual(selected(0), [])
        self.assertEqual(selected(1), [2, 3])
        self.assertEqual(selected(2), [2, 4, 5])  # parent 4 shared once; old parent 2 is eligible
        self.assertEqual(selected(3), [4, 6])
        self.assertEqual(selected(4), [])
        shuffled = self.info.clone()
        shuffled[6, 1] = 6
        with self.assertRaises(ValueError):
            read_candidates(shuffled[None], 2)

    def test_sites_and_donor_age(self):
        # A definition is eligible once as a write, possibly repeatedly as a read.
        writes = [[2, 3], [4, 5], [6, 7], [8]]
        read_uses = [[], [2, 3], [2, 4, 5], [4, 6]]
        for boundary, (expected_w, expected_r) in enumerate(zip(writes, read_uses)):
            for site, expected in (("write", expected_w), ("read", expected_r)):
                mask = site_candidates(self.info[None], boundary, site)
                self.assertEqual(mask[0].nonzero().flatten().tolist(), expected)
                age = donor_rounds(site, boundary)
                for pos in expected:
                    self.assertEqual(age, max(boundary, int(self.info[pos, 0]) + 1))
                offsets = torch.arange(1, 1 + len(expected))
                donors, _, positions, kept = counterfactual_sources(
                    self.x[None], self.info[None], mask, offsets)
                for donor, pos, k in zip(donors, positions.tolist(), kept.tolist()):
                    self.assertEqual((solve(donor, self.info)[pos] - solve(self.x, self.info)[pos]) % 23,
                                     int(offsets[k]))
        self.assertEqual(donor_rounds("write", 0), 1)
        with self.assertRaises(ValueError):
            site_candidates(self.info[None], 1, "other")

    def test_mask_sampling(self):
        candidate = read_candidates(self.info[None], 2)
        g = torch.Generator().manual_seed(11)
        self.assertFalse(draw_batch_gate(g, 0))
        self.assertTrue(draw_batch_gate(g, 1))
        self.assertFalse(sample_mask(candidate, g, 0).any())
        self.assertTrue(torch.equal(sample_mask(candidate, g, 1), candidate))
        before = torch.random.get_rng_state()
        a = sample_mask(candidate, torch.Generator().manual_seed(20))
        b = sample_mask(candidate, torch.Generator().manual_seed(20))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_donor_offsets_match_independent_solver(self):
        # Parent 6 contains literal 0 twice via different paths. A naive
        # leaf replacement by the requested delta would double the change.
        info = torch.stack([self.info, self.info])
        x = torch.stack([self.x, self.x]); original = x.clone()
        mask = read_candidates(info, 3)
        offsets = torch.tensor([11, 9, 1, 22])
        donors, rows, pos, kept = counterfactual_sources(x, info, mask, offsets)
        self.assertEqual(kept.tolist(), [0, 1, 2, 3])
        self.assertEqual(rows.tolist(), [0, 0, 1, 1])
        self.assertEqual(pos.tolist(), [4, 6, 4, 6])
        for i, (b, target) in enumerate(zip(rows.tolist(), pos.tolist())):
            self.assertEqual((donors[i] != x[b]).sum(), 1)
            actual = (solve(donors[i], info[b])[target] - solve(x[b], info[b])[target]) % 23
            self.assertEqual(actual, offsets[i].item())
        self.assertTrue(torch.equal(x, original))
        with self.assertRaises(ValueError):
            counterfactual_sources(x, info, mask, torch.zeros_like(offsets))

    def test_cancellation_skips_only_impossible_events(self):
        # Distinct parents create 23 paths from one input to producer 8.
        x, info = annotated_case([9], [
            (0, [0]), (1, [1]), (2, [1, 2]), (3, [2, 3]), (4, [3, 4]),
            (5, [4, 5]), (6, [5, 6]), (7, [3, 6, 7]), (8, [1, 8])])
        mask = read_candidates(info[None], 8)
        self.assertEqual(mask.nonzero()[:, 1].tolist(), [1, 8])
        donors, rows, pos, kept = counterfactual_sources(x[None], info[None], mask, torch.tensor([4, 6]))
        self.assertEqual((rows.tolist(), pos.tolist(), kept.tolist()), ([0], [1], [0]))
        self.assertEqual(solve(donors[0], info)[8], 0)
        empty = torch.zeros_like(mask)
        empty_donors, *indices = counterfactual_sources(x[None], info[None], empty, torch.empty(0, dtype=torch.long))
        self.assertEqual(empty_donors.shape, (0, *x.shape))
        self.assertTrue(all(v.numel() == 0 for v in indices))
        self.assertEqual(counterfactual_edits(info[None], mask, torch.tensor([4, 6]))[2].tolist(), [0])


if __name__ == '__main__':
    unittest.main()
