"""Checks for same-site frozen delta sweeps, masks and historical comparison."""
import csv
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import torch

from stage1_codebook_eval import write_csv
from stage1_data import CachedGraphs, prepare_split
from stage1_follow_inject import ARCHIVE, run_inject_follow, verify_original
from stage1_frozen_inject import run_injections
from stage1_model import LoopModel, ModelConfig


def read(path):
    with path.open(encoding="utf8") as source:
        return list(csv.DictReader(source))


class TestFollowInject(unittest.TestCase):
    def test_replay(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {}
            for split in ("test_id","depth20"):
                prepare_split(root, split, 6, wide=True)
                data[split] = CachedGraphs(root, split)
            m = LoopModel(ModelConfig(arm="C", distance_head_type="classification", d_model=8, n_heads=2))
            out = root/"follow"
            run_inject_follow(m, data, "cpu", 3, out)
            cases = read(out/"injection-cases.csv")
            rounds = read(out/"injection-rounds.csv")
            self.assertEqual(sum(int(r["window"]) for r in cases), len(rounds))
            self.assertEqual({int(r["delta"]) for r in cases}, {-5,-2,-1,1,2,5})
            for split in data:
                run_injections(m, data[split], "cpu", 3, root/split)
                old = {(r["graph_seed"], r["mode"], r["direction"]):r
                       for r in read(root/split/"injection-cases.csv")
                       if r["direction"]!="ghost" and abs(int(r["delta_vs_final"]))==5}
                self.assertTrue(old)
                for row in cases:
                    if row["split"]==split and int(row["abs_delta"])==5:
                        prior = old.pop((row["graph_seed"],row["mode"],row["direction"]))
                        for field in ("node", "donor_node", "node_by_R","graph_by_R","rho_oracle"):
                            self.assertEqual(prior[field],row[field])
                self.assertFalse(old)

    @unittest.skipUnless(ARCHIVE.exists(), "historical archive unavailable")
    def test_verify_all(self):
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(ARCHIVE) as z:
            root=Path(tmp)
            for cell in ("A-cls","C0-cls","C-cls"):
                for seed in (42,1234):
                    rows=[]
                    for split in ("test_id","depth20"):
                        with z.open(f"{cell}-s{seed}/{split}/injection-cases.csv") as f:
                            for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf8")):
                                if abs(int(r["delta_vs_final"]))==5 and r["direction"]!="ghost":
                                    rows.append(dict(**r,split=split,delta=r["delta_vs_final"],abs_delta=5))
                    write_csv(root/"injection-cases.csv",rows,[])
                    self.assertEqual(verify_original(root,cell,seed), 976 if cell=="C-cls" else 488)
                    rows[0]["graph_by_R"]="mismatch"
                    write_csv(root/"injection-cases.csv",rows,[])
                    with self.assertRaisesRegex(ValueError,"Historical probes differ"):
                        verify_original(root,cell,seed)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
