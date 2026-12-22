"""CPU-only protocol tests. No optimizer updates, no real checkpoint reads."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import first_six as base
import protocol as p
import remaining as run
import measure
import review

CPU = torch.device("cpu")
torch.set_num_threads(2)


def tiny():
    model = base.SingleInput(base.ModelConfig(width=16, layers=1))
    for block in model.blocks:
        for output in (block.proj,block.mlp[-1]):
            torch.nn.init.normal_(output.weight,std=.12)
    return model


class Matrix(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(len(p.ALL),45)
        self.assertEqual(len(set(p.REMAINING)),39)
        self.assertFalse(set(p.REMAINING).intersection(base.CASES))
        for flag, ids in {"inject":[2,4,6,8,11,13],"noise":[13],"hold":[10,11],
                          "poisson":[3,4,7,8]}.items():
            self.assertEqual([g for g in p.GROUPS if p.recipe(g+"-17")[flag]],
                             ["F"+str(i) for i in ids])
        self.assertEqual(p.recipe("F12-17")["arch"]["heads"],8)
        self.assertEqual(p.cap_at(p.recipe("F9-18"),1),12)
        for c in base.CASES:
            with self.assertRaises(ValueError):
                run.train(c, None, CPU)

    def test_pairing(self):
        for first, second in [(1,2),(3,4),(5,6),(7,8)]:
            for step in (1,30000,30001,99999):
                old = base.recipe(f"F{first}-17")
                new = p.recipe(f"F{second}-17")
                a,t = base.draw(old,step)
                b,u = p.draw(new,step)
                self.assertTrue(torch.equal(a.tokens,b.tokens))
                self.assertEqual(t,u)
                if step<=30000:
                    self.assertIsNone(p.plan_edit(new,step,b,u))
        model = base.create("F1-17",CPU)
        for group in (2,10,11,13):
            s=p.recipe(f"F{group}-17")
            other = p.create(s,CPU)
            for x,y in zip(model.parameters(), other.parameters(), strict=True):
                self.assertTrue(torch.equal(x,y))
        q,t = p.draw(p.recipe("F2-17"),30001)
        e = [p.plan_edit(p.recipe(f"F{i}-17"),30001,q,t) for i in (2,11,13)]
        for obj in e[1:]:
            for k,v in vars(e[0]).items():
                self.assertTrue(torch.equal(v,getattr(obj,k)) if torch.is_tensor(v) else v==getattr(obj,k))
        for step in range(1,30):
            self.assertEqual(p.holding(p.recipe("F10-17"),step),p.holding(p.recipe("F11-17"),step))

    def test_donor_truth_and_boundaries(self):
        s = p.recipe("F8-19")
        cases=set()
        for step in range(30001,30011):
            q,_ = p.draw(s,step)
            for t in (None,2,26):
                e = p.plan_edit(s,step,q,t)
                for j,i in enumerate(e.rows):
                    n,d,r = int(q.lengths[i]),int(e.changed[j]),int(e.rounds[j])
                    cases.add(d==0)
                    self.assertTrue(1<=r<(t or n))
                    self.assertEqual((q.tokens[i]!=e.tokens[j]).nonzero().flatten().tolist(),[d])
                    state = e.tokens[j,0]
                    for k in range(n):
                        if k:
                            state = base.WORLD.transitions[state,e.tokens[j,k]-16]
                        self.assertEqual(bool(state!=q.trace[i,k]),k>=d)
                    sites=e.sites[j].nonzero().flatten().tolist()
                    self.assertTrue(all(d<k<=n for k in sites))
                    self.assertEqual(len(sites),(n-d+3)//4)
        self.assertEqual(cases,{True,False})

    def test_detached_and_matched(self):
        a,b,eps = [torch.randn(3,5,16,requires_grad=True) for _ in range(3)]
        mask = torch.rand(3,5)<.5
        for noise in (None,eps):
            z,delta = p.substitute(a,b,mask,noise)
            torch.testing.assert_close((z-a).norm(dim=-1),delta*mask)
            ga,gb,gn = torch.autograd.grad(z.sum(),(a,b,eps),allow_unused=True)
            self.assertIsNone(gb)
            self.assertIsNone(gn)
            self.assertTrue(torch.equal(ga,(~mask)[...,None].expand_as(ga).float()))

    def test_manual_replay_and_hold(self):
        s = p.recipe("F11-17")
        q,_=p.draw(s,30001)
        m=tiny()
        for t,k,noise in ((None,5,False),(2,0,False),(14,0,True)):
            e=p.plan_edit(s,30001,q,t)
            a,b,norms=p.rollout(m,q,t,k,e,noise)
            eps=torch.randn(len(e.rows),q.tokens.size(1)+1,16,generator=base.generator(e.noise_seed))
            # Independent unpadded per-example replay, including the very last allowed edit.
            for i in [*e.rows.tolist(),next(i for i in range(64) if i not in e.rows)]:
                n=int(q.lengths[i])
                h=m.start(q.tokens[i:i+1,:n],q.lengths[i:i+1])
                j=e.rows.tolist().index(i) if i in e.rows else None
                if j is not None:
                    alt=m.start(e.tokens[j:j+1,:n],q.lengths[i:i+1])
                outputs=[]
                for r in range(1,(t or n)+k+1):
                    h=m.advance(h)
                    if j is not None and r<=int(e.rounds[j]):
                        alt=m.advance(alt)
                        if r==int(e.rounds[j]):
                            change=alt-h
                            if noise:
                                change=F.normalize(eps[j,:n+1],dim=-1)*change.norm(dim=-1,keepdim=True)
                            h=torch.where(e.sites[j,:n+1,None],h+change,h)
                    if r>=(t or n):
                        outputs.append(m.readout(h[0,n]))
                torch.testing.assert_close(a[i],outputs[0],atol=2e-5,rtol=1e-4)
                if k:
                    torch.testing.assert_close(b[i],torch.stack(outputs[1:]),atol=2e-5,rtol=1e-4)
            loss,_,_=p.objective(a,b,q.answers,.5 if k else 0.)
            ref=F.cross_entropy(a,q.answers)
            if k:
                ref=.5*ref+.5*sum(F.cross_entropy(z,q.answers) for z in b.unbind(1))/k
            torch.testing.assert_close(loss,ref)
            loss.backward()
            self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in m.parameters()))
            m.zero_grad(set_to_none=True)

    def test_log_and_no_edit(self):
        for case in ("F9-19","F11-17","F13-17","F8-19"):
            spec=p.recipe(case)
            model=tiny()
            loss,a=run.compute(model,spec,30001)
            self.assertTrue(torch.isfinite(loss))
            review.check_edits(spec,a)
            if spec["inject"]:
                a["edits"][0]["remaining"]=0
                with self.assertRaises(ValueError):
                    review.check_edits(spec,a)
        s=p.recipe("F2-18")
        q,t=p.draw(s,12)
        model=tiny()
        x,y,z=p.rollout(model,q,t,0,None)
        self.assertIsNone(y)
        self.assertIsNone(z)
        self.assertTrue(torch.equal(x,model(q.tokens,q.lengths,t)))

    def test_length_recheck_protocol(self):
        from unittest.mock import patch
        ns = measure.recheck_lengths(12)
        self.assertEqual(ns,(2,4,6,8,10,12,14,16,18,20,24,28,32,36,40,44,48))
        self.assertEqual(measure.recheck_lengths(24),ns+tuple(range(52,97,4)))
        self.assertNotIn(14,measure.LENGTHS)
        with tempfile.TemporaryDirectory() as d, patch.object(measure,"restore",return_value=(tiny(),100000)):
            dest=Path(d)/"test"
            for split,n,count in (("length-test",14,1024),("length-recheck",14,256),
                                  ("length-recheck",64,1024)):
                with self.assertRaises(ValueError):
                    measure.evaluate("F1-17",None,dest,CPU,split=split,lengths=[n],count=count)
            cp=Path(d)/"fake.pt"
            cp.write_bytes(b"test fixture")
            measure.evaluate("F1-17",cp,dest,CPU,split="length-recheck",lengths=[14],count=1024,chunk=64)
            meta=review.verified(dest)
            self.assertEqual((meta["stream"],meta["step"]),(8191,100000))
            q=base.WORLD.sample(torch.full((1024,),14),base.generator(81910014))
            with np.load(dest/"clean-14.npz") as z:
                np.testing.assert_array_equal(z["tokens"],q.tokens.numpy())
                self.assertEqual(z["pred"].shape,(42,1024))

    def test_old_checkpoint_length_eval(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            m=base.create("F1-17",CPU)
            for step in (10000,100000):
                cp=root/f"{step}.pt"
                base.save(cp,"F1-17",step,m,base.optimizer_for(m))
                if step<100000:
                    with self.assertRaises(ValueError):
                        measure.evaluate("F1-17",cp,root/"bad",CPU,split="length-test",lengths=[4],count=5)
                    continue
                measure.evaluate("F1-17",cp,root/"dev",CPU,split="length-test",lengths=[4],count=5,chunk=3)
                with np.load(root/"dev/clean-4.npz") as z:
                    self.assertEqual(z["pred"].shape,(36,5))
                self.assertTrue((root/"dev/done.json").exists())

    def test_new_checkpoint_and_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            case="F11-19"
            s=p.full_spec(case)
            m=p.create(s,CPU)
            cp=root/"sample.pt"
            run.save(cp,s,100000,m,base.optimizer_for(m))
            model,step=run.restore(cp,case,CPU)
            self.assertFalse(model.training)
            self.assertEqual(step,100000)
            self.assertTrue(all(not x.requires_grad for x in model.parameters()))
            with self.assertRaises(ValueError):
                run.restore(cp,"F2-19",CPU)
            with self.assertRaises(ValueError):
                run.restore(cp,case,CPU,resume=True)
            measure.evaluate(case,cp,root/"dev",CPU,split="length-test",lengths=[4],count=4)
            self.assertEqual(review.verified(root/"dev")["spec"],s)
            self.assertEqual(list(review.clean_pair(root/"dev",root/"dev"))[-1]["gain"],0)
            cp.write_bytes(b"not a checkpoint")
            with self.assertRaises(ValueError):
                run.restore(cp,case,CPU)

    def test_author_tasks(self):
        for c in ("P1-17","K1-18"):
            try:
                s=p.full_spec(c)
                q,_=p.draw(s,30001)
            except FileNotFoundError as exc:
                self.skipTest(str(exc))
            w=p.world(s["task"])
            for row,n in enumerate(q.lengths):
                y=q.tokens[row,0]
                for x in q.tokens[row,1:n]:
                    y=w.transitions[y,x-w.operator_offset]
                self.assertEqual(int(y),int(q.answers[row]))
            m=p.create(s,CPU)
            with tempfile.TemporaryDirectory() as d:
                measure.clean_lengths(m,s,CPU,Path(d),[4],5,4190,3)
                with np.load(Path(d)/"clean-4.npz") as z:
                    self.assertEqual(z["pred"].shape,(36,5))

    @torch.no_grad()
    def test_all_39_forward_only(self):
        for case in p.REMAINING:
            spec=p.full_spec(case)
            model=p.create(spec,CPU).eval()
            loss,row=run.compute(model,spec,30001)
            self.assertTrue(torch.isfinite(loss),case)
            review.check_edits(spec,row)
            if spec["inject"]:
                batch,budget=p.draw(spec,30001)
                edit=p.plan_edit(spec,30001,batch,budget)
                self.assertEqual(row["injected"],len(edit.rows))
                for j,e in enumerate(row["edits"]):
                    self.assertEqual(e["sites"],edit.sites[j].nonzero().flatten().tolist())
                    self.assertEqual(e["r"],int(edit.rounds[j]))
                    self.assertEqual(e["replacement"],int(edit.tokens[j,e["changed"]]))


if __name__=="__main__":
    unittest.main()
