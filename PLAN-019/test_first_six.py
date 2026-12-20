"""No optimization. Nonzero synthetic weights prevent vacuous causal/position checks."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import numpy as np
import torch

import first_six as run
import diagnostics as diag
import frozen
import review

CPU = torch.device("cpu")


def synthetic():
    torch.manual_seed(86)
    model = run.SingleInput(run.ModelConfig(width=16, layers=2))
    for block in model.blocks:
        for output in (block.proj,block.mlp[-1]):
            torch.nn.init.normal_(output.weight, std=.4)
    return model.eval()


class Protocol(unittest.TestCase):
    def test_allowlist(self):
        self.assertEqual(set(run.CASES), {"F1-17","F1-18","F1-19","F3-17","F5-17","F7-17"})
        for invalid in ["F2-17","F3-18","F10-19","P1-17"]:
            with self.assertRaises(ValueError):
                run.recipe(invalid)
        self.assertEqual(run.SAVES,(10000,20000,30000,50000,75000,100000))

    def test_schedules(self):
        for t,cap in [(1,3),(1000,3),(1001,4),(9000,11),(9001,12),
                      (20000,22),(21000,23),(21001,24),(100000,24)]:
            self.assertEqual(run.cap_at(t,24),cap)
            self.assertEqual(run.cap_at(t,12),min(cap,12))
        self.assertEqual(run.lr_at(1), run.lr_at(10000))
        self.assertLess(run.lr_at(10001),1e-4)
        self.assertAlmostEqual(run.lr_at(55000),5e-5)
        self.assertEqual(run.lr_at(100000),0)

    def test_world_and_pairing(self):
        self.assertTrue(torch.equal(run.WORLD.transitions.sort(0).values,
                                    torch.arange(16)[:,None].expand(-1,8)))
        for left, right, high in [("F1-17","F3-17",14),("F5-17","F7-17",26)]:
            for step in (1,9001,21001,100000):
                a,t = run.draw(run.recipe(left),step)
                b,u = run.draw(run.recipe(right),step)
                self.assertIsNone(t)
                self.assertTrue(2<=u<=high)
                self.assertTrue(torch.equal(a.tokens,b.tokens))
                self.assertTrue(torch.equal(a.answers,b.answers))
                self.assertEqual(u, run.draw(run.recipe(right),step)[1])
                for x,n,y in zip(a.tokens.tolist(),a.lengths.tolist(),a.answers.tolist()):
                    s = x[0]
                    for op in x[1:n]:
                        s = int(run.WORLD.transitions[s,op-16])
                    self.assertEqual(y,s)

    def test_zero_init_and_initial_gradients(self):
        model=run.create("F1-17",CPU)
        self.assertIsNot(model.readout.weight,model.embedding.weight)
        self.assertEqual(len(model.blocks),3)
        for block in model.blocks:
            self.assertTrue(block.qkv.weight.count_nonzero())
            for layer in (block.proj, block.mlp[-1]):
                self.assertFalse(layer.weight.count_nonzero() or layer.bias.count_nonzero())
        q=diag.questions(5,6,42)
        out=model(q.tokens,q.lengths)
        grads=torch.autograd.grad(torch.nn.functional.cross_entropy(out,q.answers),list(model.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.count_nonzero() for g in grads))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(
            model.parameters(),run.create("F7-17",CPU).parameters())))

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pt"
            model=run.create("F1-17",CPU)
            with mock_patch.object(torch.optim.AdamW,"step",side_effect=AssertionError):
                run.save(path,"F1-17",10000,model,run.optimizer_for(model))
                loaded,step=run.restore(path,"F1-17",CPU)
            self.assertFalse(loaded.training or any(p.requires_grad for p in loaded.parameters()))
            self.assertEqual(step,10000)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),loaded.parameters())))
            with self.assertRaises(ValueError):
                run.restore(path,"F3-17",CPU)
            path.with_suffix(".sha256").write_text("bad")
            with self.assertRaises(ValueError):
                run.restore(path,"F1-17",CPU)

    def test_mixed_lengths_both_budgets(self):
        model=synthetic()
        q=run.WORLD.sample(torch.tensor([2,6,4]),run.generator(43))
        with torch.no_grad(), mock_patch.object(model.embedding,"forward",
                wraps=model.embedding.forward) as lookup:
            fixed=model(q.tokens,q.lengths)
            self.assertEqual(lookup.call_count,1)
            for t in (None,2,9):
                logits=model(q.tokens,q.lengths,t)
                for i,n in enumerate(q.lengths.tolist()):
                    h=model.start(q.tokens[i:i+1,:n],q.lengths[i:i+1])
                    for _ in range(t or n):
                        h=model.advance(h)
                    torch.testing.assert_close(logits[i],model.readout(h[0,n]),atol=1e-5,rtol=1e-4)
            self.assertGreater((fixed-logits).abs().max(),1e-5)

    def test_causal_and_bptt(self):
        model=synthetic()
        q=diag.questions(6,2,90)
        h=model.start(q.tokens,q.lengths)
        y=model.advance(model.advance(h))
        g,=torch.autograd.grad(y[0,3,0],h)
        self.assertTrue(g[0,:3].count_nonzero())
        self.assertFalse(g[0,4:].count_nonzero() or g[1].count_nonzero())

    def test_poisson(self):
        for case,lam,hi in [("F3-17",7,14),("F7-17",13,26)]:
            w=diag.budget_weights(run.recipe(case),6)
            self.assertAlmostEqual(sum(w.values()),1.)
            self.assertAlmostEqual(w[2],math.exp(-lam)*(1+lam+lam**2/2))
            self.assertAlmostEqual(w[hi],sum(math.exp(-lam)*lam**i/math.factorial(i) for i in range(hi,100)))
            rows=list(frozen.expected(np.arange(hi),w,6,32))
            self.assertAlmostEqual(sum(r["mass"] for r in rows[1:]),1.)
            self.assertAlmostEqual(rows[0]["expected_hits"],sum(r["expected_hits"] for r in rows[1:]))

    def test_donors_and_masks(self):
        for n in (2,6,12,24):
            q=diag.questions(n,32,5190)
            for kind in ("init","op"):
                b,d=diag.donor(q,kind)
                self.assertTrue(((b.tokens!=q.tokens).sum(1)==1).all())
                self.assertTrue((b.answers!=q.answers).all())
                for r in (1,n,n+2):
                    m=dict(diag.masks(d,n,r))
                    for key,mask in m.items():
                        if key!="whole_control":
                            self.assertFalse((mask & (torch.arange(n+1)<=d[:,None])).any())
                    self.assertTrue(torch.equal(m["scatter25"],m["noise25"]))
                    self.assertTrue(torch.equal(m["tail25"].sum(1),m["scatter25"].sum(1)))
                    self.assertTrue((m["scatter10"]<=m["scatter25"]).all())

    def test_noise_pair_and_cut(self):
        h=torch.randn(3,6,16,requires_grad=True)
        b=torch.randn_like(h,requires_grad=True)
        direction=torch.nn.functional.normalize(torch.randn_like(h),dim=-1)
        m=torch.rand(3,6)>.5
        for mode in ["scatter25","noise25"]:
            z=diag.patch(h,b,m,mode,direction)
            torch.testing.assert_close((z-h)[m].norm(dim=-1),(b-h)[m].norm(dim=-1))
            gh,gb=torch.autograd.grad(z.sum(),(h,b),allow_unused=True)
            self.assertIsNone(gb)
            self.assertTrue(torch.equal(gh,(~m).unsqueeze(-1).expand_as(h).float()))

    def test_events(self):
        events=diag.clean_curves(np.array([[0],[1],[1],[0],[0],[1]]),np.array([1]))
        for name,start in [("first",1),("lost",3),("regained",5),("sustained",5)]:
            self.assertEqual(np.flatnonzero(events[name]).tolist(),[start])
        distinct,same,alt,other=diag.follow(np.array([1,0,1,2]),np.array([1,0,0,0]),np.array([1,1,1,1]))
        self.assertEqual([x.sum() for x in (distinct,same,alt,other)],[3,1,1,1])

    def test_probe_disjoint(self):
        q=diag.probe_batch(6,512,256)
        self.assertEqual(len(set(map(tuple,q.tokens.tolist()))),768)
        x=np.eye(8).repeat(4,axis=0)
        scores=diag.ridge(x,x,np.eye(8))
        np.testing.assert_array_equal(scores.argmax(1),np.arange(8))

    def test_log_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run.write_json(root/"config.json",dict(spec=run.recipe("F1-17"), start=0))
            with (root/"steps.jsonl").open("w") as f:
                for step in range(1,1001):
                    f.write(json.dumps(dict(step=step, cap=3, count=64, lr=1e-4,
                          lt=0, eq=64, gt=0, loss=2, grad_preclip=step/500,
                          clipped=step>500, correct=6))+"\n")
            block,=review.windows(root)
            self.assertEqual(block["peak_step"],1000)
            self.assertEqual(block["clip_fraction"],.5)
            run.write_json(root/"done.json",{})
            with self.assertRaises(ValueError):
                list(review.windows(root))

    def test_frozen_end_to_end(self):
        model=synthetic()
        before=[v.detach().clone() for v in model.parameters()]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            frozen.evaluate(model,CPU,run.recipe("F3-17"),root,clean_n=[2,4],
                            detail_n=[4],clean_size=12,pairs=5,fit=16,test=8)
            with (root/"paired.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(int(row["replay_mismatch"]),0)
                self.assertEqual(int(row["correct"])-int(row["clean_ok"]),
                                 int(row["helped"])-int(row["harmed"]))
                self.assertEqual(sum(int(row[k]) for k in ("original_read","donor_read","other_read")),
                                 int(row["distinguishable"]))
            with np.load(root/"paired-4-init.npz") as data:
                eq=data["modes"].tolist().index("eq")
                for r in range(1,14):
                    np.testing.assert_array_equal(data[f"pred_{r}"][0,eq],data["alt"][r-1])
            self.assertTrue((root/"sites-4-op.csv").stat().st_size)
            same=list(review.overlap(root,root,4,"op"))
            self.assertTrue(same)
            for row in same:
                self.assertEqual(row["left_hurt"],row["both_hurt"])
                self.assertEqual(row["left_back10"],row["right_back10"])
            self.assertTrue(all(r["both_hurt"]==0 for r in same if r["mode"]=="self"))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,model.parameters())))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
