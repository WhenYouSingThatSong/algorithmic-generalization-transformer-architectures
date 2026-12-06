"""Small restart regressions at a real optimizer and curriculum boundary."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from author_c import run_graph, training
from author_c.ford_exchange import FordExchange
from beyond_tasks import run as mr


def invoke(entry, *args):
    output = io.StringIO()
    with patch.object(sys, "argv", ["run", *map(str, args)]), redirect_stdout(output), redirect_stderr(io.StringIO()):
        entry.main()
    return json.loads(output.getvalue())


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)

    def assert_state_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_state_equal(a[k], b[k])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(a, b)

    def exercise_resume(self, entry, task_args):
        with tempfile.TemporaryDirectory() as tmp:
            ref, interrupted = Path(tmp) / "reference", Path(tmp) / "interrupted"
            args = ["train", *task_args, "--steps", 5, "--batch-size", 2, "--width", 8, "--layers", 1]
            invoke(entry, *args, "--record-every", 10, "--output", ref)
            original = training.write_json

            def interrupt_after_snapshot(path, data):
                if path.name == "history.json":
                    raise InterruptedError("preemption after snapshot rename")
                original(path, data)

            with patch.object(training, "write_json", interrupt_after_snapshot), self.assertRaises(InterruptedError):
                invoke(entry, *args, "--record-every", 3, "--output", interrupted)
            checkpoint = interrupted / "checkpoints" / "step-00000003.pt"
            self.assertTrue(checkpoint.exists())
            self.assertFalse((interrupted / "history.json").exists())
            (checkpoint.parent / "step-00000004.pt.partial").write_bytes(b"partial")
            invoke(entry, "resume", interrupted)
            history = json.loads((interrupted / "history.json").read_text())
            self.assertEqual([r["step"] for r in history], [3, 5])
            self.assertEqual([r["updates"] for r in history], [3, 2])
            self.assertEqual(history[-1]["examples_seen"], 10)
            final = "checkpoints/step-00000005.pt"
            a, b = [torch.load(d / final, weights_only=True) for d in (ref, interrupted)]
            self.assert_state_equal(a["model"], b["model"])
            self.assert_state_equal(a["training_state"], b["training_state"])
            self.assertEqual(a["history"][-1]["validation"], b["history"][-1]["validation"])
            if "--training" in args:
                self.assertGreater(history[-1]["interventions_cumulative"]["applied"], 0)
                self.assertEqual(history[-1]["interventions_cumulative"]["examples"], 10)
                for field in ("interventions", "by_round", "by_training_window"):
                    self.assertEqual(a.get("summary", a)[field], b.get("summary", b)[field])
            if entry is mr:
                self.assertEqual(a["summary"], b["summary"])
                self.assertEqual(history[0]["curriculum_cap_used"], 4)
                self.assertGreater(history[0]["last_update_lr"], history[0]["lr_next"])
                self.assertEqual(history[-1]["lr_next"], 0)
                rows = invoke(entry, "eval", checkpoint, "--lengths", 6, 12, 16)["results"]
                self.assertEqual(rows, history[0]["validation"]["results"])
                probe = invoke(entry, "probe", checkpoint, "--length", 4, "--batches", 1, "--batch-size", 4)
                self.assertEqual(probe["split"], "dev")
            else:
                offline = invoke(entry, "eval", checkpoint)
                for key in ("graphs", "pointer_correct", "nodes", "whole_graph_correct", "graph_weighted_batch_loss"):
                    self.assertEqual(offline[key], history[0]["validation"][key])
                self.assertEqual(offline["graphs"], 32)

            # A stop after the final snapshot, but before final export, needs no updates.
            (interrupted / "model.pt").unlink()
            with patch.object(entry, "train_loop", side_effect=AssertionError("extra update")):
                invoke(entry, "resume", interrupted)
            restored = torch.load(interrupted / "model.pt", weights_only=True)
            self.assert_state_equal(restored["model"], b["model"])
            self.assertNotIn("training_state", restored)
            self.assertEqual(len(restored["history"]), 2)

    def test_mr_checkpoints_keep_optimizer_rng_course_and_probe(self):
        self.exercise_resume(mr, ["--task", "fsc-s16-f8-a100", "--task-source", "authors",
                                  "--max-length", 4, "--curriculum-every", 2])

    def test_ford_checkpoints_keep_optimizer_rng_and_val_graphs(self):
        self.exercise_resume(run_graph, ["--task", "bellman-ford", "--rounds", 2])

    def test_mr_d_resume_keeps_oracle_dose(self):
        self.exercise_resume(mr, ["--task", "fsc-s16-f8-a100", "--task-source", "authors",
                                  "--max-length", 4, "--curriculum-every", 2, "--training", "self_correction",
                                  "--swap-probability", 1])

    def test_ford_d_resume_keeps_oracle_dose(self):
        self.exercise_resume(run_graph, ["--task", "bellman-ford", "--rounds", 2,
                                         "--training", "self_correction", "--swap-probability", 1])

    def test_ford_dose_distinguishes_early_improvement_from_impossible_distance(self):
        # Node 1 of graph A improves from 12 to 7. Its last hint has index 2;
        # graph B stops at index 1 and its padded frames are unused.
        batch = dict(weights=torch.zeros(2, 2, 2), source=torch.zeros(2, dtype=torch.long),
                     lengths=torch.tensor([3, 2]), pi=torch.zeros(2, 3, 2, dtype=torch.long),
                     reached=torch.ones(2, 3, 2, dtype=torch.bool), d=torch.zeros(2, 3, 2))
        batch["d"][0, 1:, 1] = torch.tensor([12., 7.])
        log = training.ExchangeLog()
        for i, (other, impossible) in enumerate([(9., 0), (7., 0), (4., 1)], 1):
            batch["d"][1, 1, 1] = other
            counts = FordExchange.plan(batch, 2, 1., torch.Generator().manual_seed(0)).counts
            self.assertEqual((counts["applied"], counts["finite_above_current"],
                              counts["finite_below_current"], counts["finite_below_final"]), (2, 1, 1, impossible))
            log.add(i, 1, counts)
        batch["reached"][1, 1, 1] = False
        counts = FordExchange.plan(batch, 2, 1., torch.Generator().manual_seed(0)).counts
        self.assertEqual((counts["reach_changed"], counts["finite_distance_changed"], counts["finite_below_final"]), (2, 0, 0))
        log.add(4, 1, counts)
        log.add(5, 1, FordExchange.plan(batch, 2, 0., torch.Generator().manual_seed(0)).counts)
        for totals in (log.total, log.rounds[1], log.windows[1]):
            self.assertEqual((totals["batches"], totals["clean_batches"], totals["examples"], totals["applied_slots"]), (5, 1, 10, 8))

    def test_ford_oracle_and_boundary_do_not_depend_on_model_readout(self):
        from author_c.graph_models import make_model
        from graph_tasks.model import ModelConfig
        batch = run_graph.dataset("bellman-ford", "val", None).batch(list(range(24)), "cpu")
        event = FordExchange.plan(batch, 4, 1., torch.Generator().manual_seed(8))
        r, d, s = event.rows, event.donors, event.slots
        self.assertGreater(len(r), 0)
        self.assertTrue(((r != d) & (s != batch["source"][r]) & (s != batch["source"][d])).all())
        tick = (batch["lengths"].long() - 1).clamp(max=event.after_round)
        a, b = batch["reached"][r, tick[r], s], batch["reached"][d, tick[d], s]
        self.assertTrue(((a != b) | (a & b & (batch["d"][r, tick[r], s] != batch["d"][d, tick[d], s]))).all())
        h = torch.randn(24, 16, 4, requires_grad=True)
        out = event.apply(h, torch.zeros(24, 16, 16))
        self.assert_state_equal(out[r, s], h[d, s])
        out.sum().backward()
        expected = torch.ones_like(h)
        expected[r, s] = 0
        self.assert_state_equal(h.grad, expected)
        model = make_model("bellman-ford", ModelConfig(width=8, heads=1))
        with torch.no_grad():
            clean, swapped = model(batch, 4), model(batch, 4, event)
        for original, changed in zip(clean, swapped):
            self.assert_state_equal(original[:event.after_round], changed[:event.after_round])
        self.assertFalse(torch.equal(clean[1][event.after_round], swapped[1][event.after_round]))

    def test_second_writer_cannot_modify_active_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            with training.writer_lock(Path(tmp)), self.assertRaises(RuntimeError):
                with training.writer_lock(Path(tmp)):
                    self.fail("second writer acquired the lock")
            with training.writer_lock(Path(tmp)):
                pass
