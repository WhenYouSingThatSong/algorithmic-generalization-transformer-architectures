"""Small deterministic engineering checks. Never read real model weights."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from frozen_long import calculate, collect, compare, inventory, verify, write
from frozen_long_metrics import (episodes, histories, local, paired, period, read_graph, structure)
from frozen_long_probes import sites, steady_site
from frozen_long_trace import ANCHORS, CUTS, EXTRA, WINDOWS, trace
from stage1_data import make_example
from stage1_frozen_rollout import collect_batch
from stage1_model import LoopModel, ModelConfig


def tiny(arm):
    torch.manual_seed(87)
    return LoopModel(ModelConfig(arm, layers_per_round=2, d_model=16, ffn_mult=1,
                                 distance_head_type="classification")).eval().requires_grad_(False)


def oracle(ex, extra=50):
    d = ex.distance[np.minimum(np.arange(1, ex.depth+extra+1),ex.depth)]
    return np.stack((np.maximum(d,0),d>=0,np.zeros_like(d)),axis=-1).astype(np.uint8)


class TestFrozenLong(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.examples = [make_example("sparse",8000000+i) for i in range(5)]
        cls.ex = cls.examples[0]

    def test_integer_replay_against_old_evaluator(self):
        for arm in ("A","C0","C"):
            model = tiny(arm)
            before = {k:v.clone() for k,v in model.state_dict().items()}
            old = defaultdict(Counter)
            with torch.inference_mode():
                collect_batch(model,self.examples,"cpu",50,old)
            for (axis,t,bucket),c in list(old.items()):
                if axis=="round":
                    old["overall","all",bucket].update(c)
            old = {(a,str(t),b):c for (a,t,b),c in old.items()}
            _,new,_,_ = collect(model,self.examples,"cpu",50,extended=True)
            with TemporaryDirectory() as tmp:
                compare(new,old,Path(tmp))
                old["extra","1","all"]["fr_hits"] += 1
                with self.assertRaises(ValueError):
                    compare(new,old,Path(tmp))
                self.assertTrue((Path(tmp)/"differences.csv").exists())
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in model.state_dict().items()))

    def test_censor_relapse(self):
        a = np.zeros((51,4),bool)
        a[1:,0] = True
        a[2:,1] = True
        a[1:10,2] = True
        a[1:11,3] = True
        result = histories(a)
        self.assertEqual(result["held50"].tolist(),[True,False,False,False])
        self.assertEqual(result["censored50"].tolist(),[False,True,False,False])
        self.assertEqual(result["held10"].tolist(),[True,True,False,True])
        self.assertEqual(result["relapse"].tolist(),[0,0,10,11])

    def test_errors_and_censoring(self):
        e = self.ex
        d = oracle(e)
        node = 1 if e.source == 0 else 0
        d[e.depth:,node,0] += 1
        d[e.depth+3,node,0] -= 1
        d[:,e.source,0] = 99
        out = episodes(e,*read_graph(e,d)[:4])
        self.assertEqual(out[:,1:4].tolist(),[[e.depth+1,e.depth+3,e.depth+4],
                                              [e.depth+5,e.depth+50,0]])

    def test_recurrence_requires_repetition(self):
        a = np.stack([np.arange(40)%3,np.arange(40),np.ones(40)],1)
        self.assertEqual(period(a).tolist(),[3,0,1])
        self.assertEqual(period(a[:29]).tolist(),[0,0,0])

    def test_clean_oracle_and_source(self):
        for e in self.examples:
            obs = read_graph(e,oracle(e))
            ctx = local(e,*obs[:4])
            ix = np.arange(len(e.neighbors)) != e.source
            self.assertFalse(ctx["oracle_err"][:,ix].any())
            self.assertFalse(ctx["relaxed_err"][:,ix].any())
            self.assertTrue((structure(e)["cycle"][ix] != 0).all())

    def test_paired_no_changes_and_high_error(self):
        e = self.ex
        a = oracle(e)
        b = a.copy()
        b[-1,:,0] += 10
        vals, _ = paired([e],{str(e.seed):a},{str(e.seed):b},50)
        final = next(x for x in vals if x["offset"]==50 and x["group"]=="both_ok")
        self.assertEqual(final["delta"],1-len(e.neighbors))
        self.assertEqual(final["left_held"],len(e.neighbors)-1)

    def test_site_definitions(self):
        for ex in [*self.examples,make_example("depth20",6000001)]:
            result = sites(ex)
            if result:
                t,v,u,w = result
                self.assertTrue(ex.distance[t-1,u] > ex.distance[t,u])
                self.assertTrue(ex.distance[t,v] > ex.distance[t+1,v])
                self.assertIn(u,ex.neighbors[v])
                if w != -1:
                    self.assertIn(w,ex.neighbors[v])
                    self.assertNotEqual(u,w)
            steady = steady_site(ex)
            if steady:
                v,lo,hi = steady
                self.assertEqual(ex.distance[-1,lo]+2,ex.distance[-1,hi])
                self.assertNotIn(ex.source,steady)

    def test_receipt_detects_mutation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"raw").write_bytes(b"initial")
            write(path/"done.json",dict(spec="a",files=inventory(path)))
            verify(path,"a")
            (path/"raw").write_bytes(b"change")
            with self.assertRaises(ValueError):
                verify(path,"a")

    def test_nonfinite_stops(self):
        model = tiny("C")
        model.hidden_gate.weight.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            trace(model,self.examples,"cpu",1,"FR")

    def test_short_horizon(self):
        self.assertEqual(EXTRA,100)
        self.assertEqual(max(CUTS),EXTRA)
        self.assertLessEqual(max(ANCHORS)+20,EXTRA)
        self.assertEqual([t for a,b in WINDOWS for t in range(a,b+1)],list(range(1,EXTRA+1)))

    def test_full_path_including_interventions(self):
        from frozen_long import rows
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            count = len(self.examples)
            calculate(folder,tiny("C"),self.examples,"sparse","C",42,"cpu",EXTRA,probe_count=count,verbose=False)
            self.assertEqual(len(rows(folder/"rounds.csv")),2*(EXTRA+1))
            self.assertEqual({r["anchor"] for r in rows(folder/"branches.csv")},
                             {"moving","0","50"})
            with np.load(folder/"FR.npz",allow_pickle=False) as db:
                for ex in self.examples:
                    self.assertEqual(len(db[str(ex.seed)]),ex.depth+100)
            self.assertEqual(len(rows(folder/"state_period.csv")),count*2)
            for row in rows(folder/"branches.csv"):
                self.assertEqual(int(row["hits"])-int(row["clean"]),int(row["rescued"])-int(row["harmed"]))
                if row["mode"]=="identity":
                    self.assertEqual(int(row["harmed"])+int(row["rescued"]),0)
            self.assertEqual(len(rows(folder/"zero_base.csv")),7*count)


if __name__ == "__main__":
    unittest.main()
