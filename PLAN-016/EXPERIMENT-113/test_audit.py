"""Offline CPU unit tests. No dataset, checkpoint, LoopModel or optimizer."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "PLAN-014"))
import numpy as np
import torch
from checks import slow_reference
from release import require_release
from stage1_data import collate, Example
from stage2_transfer import Transfers, START
from supervision import Policy, Intervention, masked_loss, D1
from stage1_model import round_loss


def fixture(seed, base, small=False):
    # Node 1 is overwritten by 2 at round 1. Node 3 must hold, 4 must
    # revise, 5 is newly reachable, 6 gains a tie, 7 must hold too.
    edges = [[], [(0,4)], [(0,2)], [(0,5),(1,1)], [(0,5),(1,1),(2,2)],
             [(1,1)], [(0,5),(1,3)], [(0,5),(1,1)]]
    if small:
        edges = edges[:4]
    n = len(edges)
    nb = np.full((n,5), -1, dtype=int)
    wt = np.zeros_like(nb)
    for v,row in enumerate(edges):
        for k,(u,w) in enumerate(row):
            nb[v,k],wt[v,k] = u,w
    d = np.array([[0,-1,-1,-1,-1,-1,-1,-1], [0,4,2,5,5,-1,5,5],
                  [0,4,2,5,4,5,5,5], [0,4,2,5,4,5,5,5]])[:,:n]
    p = np.array([[0]*8, [0,1,1,1,1,0,1,1], [0,1,1,3,4,1,1,3],
                  [0,1,1,3,4,1,1,3]], dtype=np.uint8)[:,:n]
    return Example(seed,0,base,3,0.,0.,nb,wt,np.where(d>=0,d+base,d),p)


class Audit(unittest.TestCase):
    def setUp(self):
        self.b = collate([fixture(1,10), fixture(2,0,True)])
        t = Transfers([(0,1,NS(t=1,target=1,donor=2,truth=14,delta=-2))], 2)
        self.d2, self.d3 = [Intervention(self.b,t,6,a) for a in ("D2","D3")]

    def test_selection(self):
        slow_reference(self.b,self.d2,self.d3)
        self.assertEqual(self.d3.hold_counts[1], [2,0,0,0,0])
        self.assertEqual(self.d3.skip[2,1,0].nonzero().flatten().tolist(), [3,7])
        self.assertTrue(self.d2.skip[2,1,0,4] and self.d2.skip[2,1,0,5])
        self.assertEqual(self.d2.skip[2,:,0,6].tolist(), [False, False, True])
        self.assertFalse(self.d3.skip[2,:,0,6].any())
        self.assertFalse(self.d3.skip[:,:,1].any())

    def test_target_on_cycle(self):
        # A synthetic cycle brings the error back to the target at r=5.
        # Original distances reach 6 at node 1 and 7 at node 3.
        e = fixture(3,0,True)
        e.neighbors[:] = [[-1]*5,[2,3,-1,-1,-1],[0,-1,-1,-1,-1],[1,-1,-1,-1,-1]]
        e.weights[:] = [[0]*5,[5,1,0,0,0],[1,0,0,0,0],[1,0,0,0,0]]
        e.distance[:] = [[0,-1,-1,-1],[0,-1,1,-1],[0,6,1,-1],[0,6,1,7]]
        e.parent_bits[:] = [[0]*4,[0,0,1,0],[0,1,1,0],[0,1,1,1]]
        b = collate([e])
        t = Transfers([(0,3,NS(t=3,target=1,donor=2,truth=6,delta=-5))],1)
        m,n = [Intervention(b,t,10,a) for a in ("D2","D3")]
        slow_reference(b,m,n)
        self.assertTrue(m.skip[5,1,0,1])
        self.assertFalse(n.skip[:,:,0,1].any())
        self.assertEqual(n.hold_counts[3], [1,0,1,0,1,0,0])

    def test_denominators_and_gradients(self):
        torch.manual_seed(113)
        x = self.b.inputs
        z = self.b.target(2)
        r = torch.randn(*x.valid.shape,requires_grad=True)
        d = torch.randn(*r.shape,144,requires_grad=True)
        p = torch.full_like(x.weights,0.2,dtype=torch.float32,requires_grad=True)
        o = NS(reach_logit=r, distance_logits=d, pred_prob=p)
        for arm,m in zip(("D2","D3"),(self.d2,self.d3)):
            loss = masked_loss(o,x,z,m.skip[2],arm)
            grads = torch.autograd.grad(loss,(r,d,p))
            orig = torch.autograd.grad(round_loss(o,x,z),(r,d,p))
            for j,(g,g0) in enumerate(zip(grads,orig)):
                valid = x.valid & ~x.source
                if j: valid &= z[1]
                keep = valid & ~m.skip[2,j]
                ratio = valid.sum()/keep.sum() if arm=="D2" else 1
                torch.testing.assert_close(g[keep],g0[keep]*ratio)
                self.assertFalse(g[~keep].any())
            torch.testing.assert_close(masked_loss(o,x,z,m.skip[1],arm),round_loss(o,x,z))

    def test_pairing(self):
        for seed in (42,1234,7,2024,2025,2026,7777):
            for offset in range(8):
                a,b,c = [p.prepare(self.b,START+offset,2) for p in
                         (D1(seed),Policy(seed,"D2"),Policy(seed,"D3"))]
                self.assertEqual(a.groups,b.groups)
                self.assertEqual(a.groups,c.groups)
                slow_reference(self.b,b,c)
            self.assertIsNone(Policy(seed,"D3").prepare(self.b,START-1,2))

    def test_no_release(self):
        with self.assertRaises(SystemExit):
            require_release(Path(__file__).parent / "unreleased")


if __name__ == "__main__":
    unittest.main()
