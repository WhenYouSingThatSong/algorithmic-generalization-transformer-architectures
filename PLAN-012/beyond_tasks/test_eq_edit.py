import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stderr
import io
import sys

import torch

from beyond_tasks import make_world, run, eq_batch
from beyond_tasks.eq_edit import plan, check_world, donor_states, writes, TASKS
from beyond_tasks.model import BeyondLoop, ModelConfig
from beyond_tasks.eq_eval import evaluate, paired


class EditTests(unittest.TestCase):
    def test_batch_preflight(self):
        prefixes = {eq_batch.c_prefix(task, seed) for task in TASKS for seed in eq_batch.SEEDS}
        self.assertEqual(len(prefixes), 9)
        cfg = dict(eq_batch.COMMON, **eq_batch.EDIT, task=TASKS[0], seed=17)
        eq_batch.settings(TASKS[0], 17, "D", cfg)
        for k, bad in (("seed",18), ("site","prefix_pos"), ("steps",5000), ("swap_probability",0)):
            with self.assertRaises(ValueError):
                eq_batch.settings(TASKS[0],17,"D",dict(cfg, **{k:bad}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            path.write_bytes(b"not the historical C")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                eq_batch.verify(path,TASKS[0],17,"C","cpu")

    def test_replay_and_gradient(self):
        for task in TASKS:
            # Small synthetic worlds for CPU-only tests. Author worlds checked in smoke.
            w = make_world(task, 42)
            check_world(w)
            rng = torch.Generator().manual_seed(100)
            b = w.sample(torch.arange(2, 13).repeat(3), rng)
            orig = b.tokens.clone()
            self.assertIsNone(plan(w,b,rng,0))
            e = plan(w, b, rng, 1.)
            self.assertTrue(torch.equal(orig, b.tokens))
            self.assertTrue(torch.equal(e.rows, (b.lengths>=4).nonzero().flatten()))
            for i, idx in enumerate(e.rows):
                j, r, n = int(e.positions[i]), int(e.rounds[i]), int(b.lengths[idx])
                self.assertTrue(1 <= j < r <= n-2)
                self.assertEqual((e.donor.tokens[i] != b.tokens[idx]).nonzero().flatten().tolist(), [j])
                value = int(b.tokens[idx,0])
                for k in range(1,n):
                    value = int(w.transitions[value,int(e.donor.tokens[i,k])-w.operator_offset])
                    self.assertEqual(value,int(e.donor.trace[i,k]))
                    self.assertEqual(value != int(b.trace[idx,k]), k >= j)
            m = BeyondLoop(w.symbols, ModelConfig("mr",16,2,1))
            vals, _ = donor_states(m,e,"cpu")
            self.assertFalse(vals.requires_grad)
            hooks = writes(e, vals)
            _, states = m(b.tokens,b.lengths,return_states=True)
            logits, dirty = m(b.tokens,b.lengths,intervention=hooks,return_states=True)
            for i, idx in enumerate(e.rows):
                r,n = int(e.rounds[i]),int(b.lengths[idx])
                torch.testing.assert_close(states[:r,idx],dirty[:r,idx])
                torch.testing.assert_close(states[:,idx,:n],dirty[:,idx,:n])
                _, ref = m(e.donor.tokens[i:i+1],e.donor.lengths[i:i+1],rounds=r,return_states=True)
                torch.testing.assert_close(vals[i],ref[-1,0,n],atol=1e-5,rtol=1e-5)
            clean = b.lengths < 4
            torch.testing.assert_close(states[:,clean],dirty[:,clean])
            logits.sum().backward()
            self.assertTrue(torch.isfinite(m.embedding.weight.grad).all())
            h = next(iter(hooks.values()))
            state = states[0].detach().requires_grad_()
            changed = h.apply(state,None,None)
            changed.sum().backward()
            expected = torch.ones_like(state)
            expected[h.rows,h.eq] = 0
            torch.testing.assert_close(state.grad, expected)

    def test_eval(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in TASKS:
                p = Path(temp)/task
                w = make_world(task,42)
                m = BeyondLoop(w.symbols,ModelConfig("mr",16,2,1))
                rows = evaluate(m,w,task,p,lengths=(15,20),batches=1,batch_size=4)
                self.assertTrue((p/"j1.csv").is_file())
                self.assertTrue((p/"j1-summary.csv").is_file())
                self.assertTrue(all(r["count"] == 4 for r in rows if r["subset"]=="all"))
                for r in rows:
                    if r["mode"] == "native" and r["extra"] == 0 and r["subset"] == "all":
                        rng = torch.Generator().manual_seed(run.SPLIT_SEEDS[r["split"]]+r["n"])
                        self.assertEqual(r["correct"],run.score(m,w,r["n"],[None],1,4,rng,"cpu")[0]["correct"])
                cases = p/"cases.jsonl.gz"
                self.assertTrue(all(r["gained"]==r["lost"]==0 for r in paired(cases,cases,p)))
                if task == TASKS[0]:
                    original = cases
                else:
                    with self.assertRaisesRegex(ValueError,"Unpaired"):
                        paired(original,cases,p)

    def test_restart_and_clean_pair(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            def train(name, resume=False):
                path = Path(tmp)/name
                args = ["run","resume",str(path)] if resume else [
                    "run","train","--task",TASKS[0],"--task-source","authors","--steps","6",
                    "--curriculum-every","1","--record-every","3","--batch-size","8",
                    "--width","16","--layers","1","--output",str(path)]
                if not resume and name != "clean":
                    args.extend(["--training","self_correction","--site","eq","--swap-mode","eq_edit",
                                 "--swap-probability","0" if name=="off" else "1"])
                with patch.object(sys,"argv",args), patch("builtins.print"):
                    run.main()
                return torch.load(path/"checkpoints/step-00000006.pt",weights_only=True)
            clean, off, ref = train("clean"), train("off"), train("ref")
            torch.testing.assert_close(clean["model"],off["model"],atol=0,rtol=0)
            torch.testing.assert_close(clean["training_state"]["generators"]["data"],
                                       ref["training_state"]["generators"]["data"])
            from author_c.training import TrainingRun
            original = TrainingRun.record
            def halt(self,*args,**kwargs):
                original(self,*args,**kwargs)
                raise InterruptedError
            with patch.object(TrainingRun,"record",halt), self.assertRaises(InterruptedError):
                train("restart")
            recovered = train("restart",True)
            self.assertGreater(ref["summary"]["interventions"]["applied"],0)
            self.assertEqual(ref["summary"],recovered["summary"])
            torch.testing.assert_close(ref["model"],recovered["model"],atol=0,rtol=0)
