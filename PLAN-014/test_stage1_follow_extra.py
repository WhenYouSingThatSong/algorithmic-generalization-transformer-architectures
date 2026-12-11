"""Check that raw trajectories preserve graph identity, masks and both branches."""
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path
import tempfile
import unittest

from stage1_data import make_example
from stage1_extra_frozen import Decisions, check_counts, write_graphs
from stage1_follow_rollout import run_rollout_follow
from stage1_model import LoopModel, ModelConfig


class ExtraFrozenTests(unittest.TestCase):
    def test_raw_coverage_and_recount(self):
        examples = [make_example("test_id", 3_000_000 + i) for i in range(4)]
        graphs = {ex.seed: ex for ex in examples}
        data = {"test_id": examples}
        self.assertGreater(len({ex.depth for ex in examples}), 1)
        for arm, head in (("C0", "classification"), ("C", "regression")):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                write_graphs(path / "graphs.csv", examples)
                model = LoopModel(ModelConfig(arm=arm, d_model=8, n_heads=2, distance_head_type=head))
                with ExitStack() as stack:
                    record = Decisions(path, stack, data, head == "regression")
                    result = run_rollout_follow(model, data, "cpu", 4, path, record=record)
                check_counts(record.counts, data)
                seen = set()
                hits = {"fr": 0, "tf": 0}
                with gzip.open(path / "test_id.csv.gz", "rt", encoding="utf8") as stream:
                    for row in csv.DictReader(stream):
                        ex = graphs[int(row["graph_seed"])]
                        t = int(row["round"])
                        self.assertNotIn((ex.seed, t), seen)
                        seen.add((ex.seed, t))
                        self.assertTrue(1 <= t <= ex.depth + 50)
                        for prefix in hits:
                            for name in ("d", "reach", "parent_slot"):
                                self.assertEqual(len(row[f"{prefix}_{name}"].split()), len(ex.neighbors))
                            self.assertEqual(prefix + "_scalar" in row, head == "regression")
                            if t <= ex.depth:
                                for node, value in enumerate(row[prefix + "_d"].split()):
                                    target = ex.distance[t, node]
                                    if node != ex.source and target >= 0 and int(value) == target:
                                        hits[prefix] += 1
                for prefix, count in hits.items():
                    self.assertEqual(count, result["test_id"]["overall"][prefix + "_hits"])
