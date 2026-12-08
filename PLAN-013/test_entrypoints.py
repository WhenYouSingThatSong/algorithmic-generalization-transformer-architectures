import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import demo
import diagnose


class QueueTest(unittest.TestCase):
    def test_next_job_uses_first_free_gpu_across_seeds(self):
        jobs = [(s, 150, group, site) for s in (42, 43) for group, site in demo.JOBS]
        # Hold two GPUs until the third has started work on the next seed.
        started = threading.Barrier(3)
        next_seed = threading.Event()
        calls = []
        lock = threading.Lock()

        def fake_run(args, seed, epoch, group, site, gpu, lock_fd):
            job = (seed, epoch, group, site)
            with lock:
                calls.append((job, gpu))
            if job in jobs[:3]:
                started.wait(timeout=5)
                if gpu != 7:
                    self.assertTrue(next_seed.wait(timeout=5))
            if job == jobs[6]:
                next_seed.set()

        with patch.object(demo, "run_one", side_effect=fake_run):
            demo.run_queue(SimpleNamespace(gpus=[4, 7, 5]), jobs, 0)
        self.assertCountEqual([job for job, gpu in calls], jobs)
        self.assertEqual([gpu for job, gpu in calls if job in jobs[3:7]], [7] * 4)

    def test_existing_arm_resumes_and_new_arm_starts_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(out=root, microbatch=32, eval_batch=32,
                                   train_data="train.pt", id_data="id.pt", ood_data="ood.pt")
            for seed in (42, 43):
                arm = root / f"C-clean-2L16H128-s{seed}"
                arm.mkdir()
                if seed == 42:
                    (arm / "last.pt").touch()
                metrics = dict(graphs=1, graph_values_correct=1)
                row = dict(epoch=150, id=metrics, ood=metrics, train={"slots_per_100": 0.})
                (arm / "metrics.json").write_text(json.dumps([row]))
                with patch.object(demo.subprocess, "run") as child:
                    demo.run_one(args, seed, 150, "C", "clean", 7, 5)
                cmd = child.call_args.args[0]
                self.assertEqual("--resume" in cmd, seed == 42)
                self.assertEqual(cmd[cmd.index("--epochs") + 1], "150")
                self.assertEqual(cmd[cmd.index("--device") + 1], "cuda:7")


class DiagnosisTest(unittest.TestCase):
    def test_new_seed_epoch_and_training_subset(self):
        torch.set_num_threads(1)
        model, tok = diagnose.build_model()
        # Two 32-node cases with different budgets ensure ending graph counts are grouped correctly.
        y = torch.zeros((2, 32, 6), dtype=torch.long)
        y[..., 0] = tok.syntax_tok2idx["VARIABLE"]
        info = torch.full_like(y, -1)
        info[..., 0] = 0
        info[..., 1] = 0
        info[1, -1, 0] = 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "training.pt"
            torch.save(dict(tokenized_dataset=y, dataset_info=info), data)
            digest = diagnose.training.digest(data)
            for label in diagnose.PRESETS["cd"]["labels"]:
                group, site = diagnose.pathway(label)
                arm = root / f"{label}-2L16H128-s43"
                arm.mkdir()
                (arm / "run.json").write_text(json.dumps({"paths": {"train": str(data)}}))
                identity = dict(seed=43, group=group, site=site, data_sha256={"train": digest})
                torch.save(dict(epoch=150, identity=identity, model=model.state_dict()), arm / "epoch-150.pt")
            final = root / "reports" / "final.csv"
            argv = ["diagnose.py", "--runs", tmp, "--preset", "cd", "--seed", "43", "--epochs", "150",
                    "--split", "train", "--device", "cpu", "--out", str(root / "detail.csv"),
                    "--final-out", str(final)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                diagnose.main()
            with final.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual((row["seed"], row["epoch"], row["split"]), ("43", "150", "train"))
                self.assertEqual((row["graphs_in_bucket"], row["nodes"]), ("1", "32"))
                self.assertEqual((row["data_sha256"], row["matches_run_split"]), (digest, "True"))


if __name__ == "__main__":
    unittest.main()
