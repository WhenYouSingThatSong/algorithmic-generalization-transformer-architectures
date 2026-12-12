import random
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulator import Graph, step
from stage1_data import make_example, collate
from stage1_model import ModelConfig, LoopModel, round_loss
from stage1_train import train_update, optimizer_for
from stage2_sites import sample, exact_effect
from stage2_transfer import Policy, START, transplant


class DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = [make_example("train", 1000000+i) for i in range(12)]
        cls.batch = collate(cls.examples)
        cls.config = ModelConfig("C", "scalar_fourier", 2, d_model=16, distance_head_type="classification")

    def test_sampling(self):
        rng = random.Random(4)
        cells = set()
        for ex in self.examples:
            for _ in range(40):
                s = sample(ex.distance,ex.source,ex.depth+3,rng)
                self.assertTrue(1 <= s.t < ex.depth+3)
                self.assertEqual(s.phase == "active", s.t < ex.depth)
                self.assertEqual(len({s.target,s.donor,ex.source}),3)
                dist = ex.distance[min(ex.depth,s.t)]
                self.assertTrue(min(dist[s.target],dist[s.donor]) >= 0)
                self.assertEqual(s.delta,int(dist[s.donor])-int(dist[s.target]))
                cells.add((s.phase,s.delta))
        self.assertEqual(len(cells),12)
        self.assertIsNone(sample(np.array([[0,-1],[0,1],[0,1]]),0,4,rng))

    def test_oracle(self):
        rng = random.Random(123)
        for ex in self.examples:
            g = Graph(len(ex.neighbors),ex.source,ex.base,tuple(
                (int(u),v,int(w)) for v,us in enumerate(ex.neighbors)
                for u,w in zip(us,ex.weights[v]) if u>=0))
            T = ex.depth+6
            for phase in ("active","stable"):
                s = sample(ex.distance,ex.source,T,rng,phase=phase)
                vals = list(map(lambda v: None if v<0 else int(v), ex.distance[min(s.t,ex.depth)]))
                vals[s.target] = vals[s.donor]
                for row in exact_effect(ex,s,T):
                    vals = step(g,tuple(vals),"bellman")
                    tr = ex.distance[min(s.t+row["R"],ex.depth)]
                    self.assertEqual(row["distance"],sum((d if d is not None else -1)!=y for y,d in zip(tr,vals)))
                    self.assertEqual(row["reach"],0)
                    if row["R"] == 1:
                        self.assertEqual(row["target"],0)

    def test_grads(self):
        state = [torch.randn(3,5,*size,requires_grad=True) for size in ((9,),(),(16,))]
        index = torch.tensor([0,2])
        target, donor = torch.tensor([2,3]), torch.tensor([3,2])
        new = transplant(state,index,target,donor)
        for a,b in zip(state,new):
            ref = a.detach().clone()
            ref[index,target] = a.detach()[index,donor]
            torch.testing.assert_close(ref,b)
            b.sum().backward()
            expected = torch.ones_like(a)
            expected[index,target] = 0
            torch.testing.assert_close(a.grad,expected)

    def test_dose_and_replay(self):
        p = Policy(42)
        self.assertIsNone(p.prepare(self.batch,START-1,2))
        expected = p.prepare(self.batch, START, 2)
        self.assertEqual(p.prepare(self.batch, START, 2).groups,expected.groups)
        p.settings["probability"] = 1
        tx = p.prepare(self.batch,START,2)
        self.assertEqual(tx.eligible,len(self.examples))
        self.assertEqual(len({i for group in tx.groups.values() for i,_,_ in group}),len(self.examples))

    def test_original_targets_every_round(self):
        torch.manual_seed(3)
        m = LoopModel(self.config)
        opt,sched = optimizer_for(m,.001,10)
        policy = Policy(18)
        policy.settings["probability"] = 1
        batch = self.batch
        tx = policy.prepare(batch,START,3)
        with self.assertRaises(ValueError):
            train_update(m,batch,opt,sched,3,teacher_prob=1.,transfers=tx)
        diagnostics = {}
        with patch("stage1_train.round_loss",wraps=round_loss) as seen:
            train_update(m,batch,opt,sched,3,transfers=tx,diagnostics=diagnostics)
        self.assertEqual(seen.call_count,int(batch.depth.max())+3)
        for t,call in enumerate(seen.call_args_list,1):
            self.assertIs(call.args[1],batch.inputs)
            for actual,expected in zip(call.args[2],batch.target(t)):
                torch.testing.assert_close(actual,expected)
        self.assertEqual(len(diagnostics["transfers"]),len(self.examples))

    def test_no_intervention_identical(self):
        torch.manual_seed(17)
        clean = LoopModel(self.config)
        other = LoopModel(self.config)
        other.load_state_dict(clean.state_dict())
        policy = Policy(17)
        policy.settings["probability"] = 0.
        a = train_update(clean,self.batch,*optimizer_for(clean,.001,10),2)
        b = train_update(other,self.batch,*optimizer_for(other,.001,10),2,
                         transfers=policy.prepare(self.batch,START,2))
        self.assertEqual(a,b)
        torch.testing.assert_close(clean.state_dict(),other.state_dict(),atol=0,rtol=0)

    def test_same_oracle_for_transplant_and_explicit_override(self):
        rng = random.Random(9)
        for ex in self.examples:
            site = sample(ex.distance,ex.source,ex.depth+1,rng)
            expected = list(exact_effect(ex,site,site.t+5))
            actual = list(exact_effect(ex,site,site.t+5,overrides={site.target:site.truth+site.delta}))
            self.assertEqual(expected,actual)

    def test_paired_rollouts(self):
        from stage2_probes import choose, probe_batch
        model = LoopModel(self.config).eval()
        for mode in ("active","stable","rollback","edited_graph"):
            selected = [(ex,p) for ex in self.examples if (p:=choose(ex,mode))]
            examples,probes = zip(*selected[:3])
            self.assertEqual(len(probes),3)
            for ex,p in zip(examples,probes):
                self.assertEqual(choose(ex,mode),p)
                self.assertNotIn(ex.source,p.changes)
                self.assertNotEqual(ex.distance[p.t,p.target],p.changes[p.target])
                if mode == "rollback":
                    self.assertGreater(p.t,1)
            rows = list(probe_batch(model,examples,probes,mode,"cpu",window=3))
            for row in rows:
                self.assertEqual(len(row["damaged"].split()),3)
                self.assertEqual(row["new_outside"],sum(map(int,row["new_by_round"].split())))
                self.assertEqual(row["end_ok"],int(row["damaged"].split()[-1]==row["targets"].split()[-1]))

    def test_no_selection_and_complete_receipt(self):
        # Synthetic log fixture, not optimizer updates.
        from stage2_d import training_audit, SEEDS, baseline_sha
        from stage1_train import teacher_probability
        self.assertEqual(len({baseline_sha(s) for s in SEEDS}),7)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with (run/"steps.jsonl").open("w") as f:
                for k in range(1,6251):
                    prob = teacher_probability(k,1563)
                    row = dict(step=k,epoch=1+(k-1)//625,batch=1+(k-1)%625,
                               teacher_probability=prob,teacher_graph_rounds=round(320*prob),
                               graph_rounds=320,lr=.001,clip_limit=1,clipped=False,loss=.5,preclip_norm=.2)
                    if k >= START:
                        event = dict(t=3,phase="active",delta=1,graph=k,target=1,donor=2,changed=True,
                                     target_ok=True,donor_ok=True,below_final=False,after_reach=1.,
                                     code_l2=.1,hidden_l2=.8)
                        row.update(eligible_graphs=32,transfers=[event])
                    print(json.dumps(row),file=f)
            with (run/"training.jsonl").open("w") as f:
                for e in range(1,11):
                    print(json.dumps(dict(epoch=e,selection_eligible=False,best_updated=False,
                        max_preclip_norm=.2,clipped_steps=0,train_loss=.5,val_id={})),file=f)
            torch.save(dict(intervention=Policy(42).settings,seed=42,selection=["last.pt"],epoch=10,
                            epochs=10,initial_lr=.001,splits_opened=["train","val_id"],val_id={},
                            optimizer={"state":{1:1}},scheduler={"last_epoch":6250}),run/"last.pt")
            (run/"warmup.pt").touch()
            audit = training_audit(run,42)
            self.assertEqual((audit["events"],audit["eligible"]),(4375,140000))
            (run/"best_id.pt").touch()
            with self.assertRaises(ValueError):
                training_audit(run,42)

    def test_check_pairing_fails_on_shifted_target(self):
        from stage2_report import matched
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp)
            for arm in ("C","D"):
                (pair/arm).mkdir()
                (pair/arm/"cases.csv").write_text("graph,node\n1,2\n")
            self.assertEqual(len(list(matched(pair,"cases.csv",("graph","node")))),1)
            (pair/"D"/"cases.csv").write_text("graph,node\n1,3\n")
            with self.assertRaises(ValueError):
                list(matched(pair,"cases.csv",("graph","node")))
