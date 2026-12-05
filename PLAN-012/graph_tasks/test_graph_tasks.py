import heapq
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from graph_tasks.coloring import Coloring
from graph_tasks.common import Graph, Instance
from graph_tasks.config import Config
from graph_tasks.evaluate import evaluate, generator, local_color_probe
from graph_tasks.intervention import Intervention
from graph_tasks.model import GraphLoop, ModelConfig
from graph_tasks.path import WeightedPath
from graph_tasks.run import main, train
from graph_tasks.paired import paired_probe


def cpu(seed):
    return generator("cpu", seed)


class TaskTests(unittest.TestCase):
    def test_coloring_rejects_distance_filters_across_evaluators(self):
        cfg = Config(Coloring(), ModelConfig(8, 2), 6, 3)
        model = GraphLoop(cfg.task, cfg.model)
        for error_mode in ("below_optimal", "underestimate", "overestimate"):
            invalid = replace(cfg, error_mode=error_mode)
            with self.subTest(error_mode=error_mode):
                with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                    invalid.validate()
                with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                    evaluate(model, invalid, "continuous", 6, 3, 1, "dev", "cpu", swapped=True)
                with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                    paired_probe({"C": (model, "continuous")}, invalid, 6, 3, 1, "dev", "cpu")

    def test_eval_cli_uses_and_reports_its_own_perturbation(self):
        cfg = Config(Coloring(), ModelConfig(8, 2), 6, 3, batch_size=8,
                     swap_mode="gaussian_noise", noise_scale=0., swap_probability=0., swap_after_round=2)
        model = GraphLoop(cfg.task, cfg.model)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model.pt"
            torch.save(dict(config=cfg.as_dict(), training="self_correction", channel="continuous",
                            model=model.state_dict()), ckpt)
            def evaluate_cli(probe, *args):
                argv = ["graph_tasks", "eval", str(ckpt), "--batches", "1", "--probe", probe, *args]
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
                    main()
                report = json.loads(output.getvalue())["evaluation"]
                self.assertEqual(report["probe"], probe)
                return report

            with self.assertRaisesRegex(ValueError, "Coloring requires error_mode='any'"):
                evaluate_cli("swap", "--error-mode", "below_optimal")
            self.assertEqual(evaluate_cli("clean")["perturbation"], {"mode": "none"})
            default = evaluate_cli("swap")["perturbation"]
            self.assertEqual((default["mode"], default["swap_probability"], default["after_round"]),
                             ("semantic_swap", 0.5, "random"))
            for mode in ("same_readout_swap", "gaussian_noise"):
                args = ("--noise-scale", "0") if mode == "gaussian_noise" else ()
                report = evaluate_cli("swap", "--swap-mode", mode, "--swap-probability", "1",
                                      "--after-round", "1", "--cross-slot-pool", *args)
                params = report["perturbation"]
                self.assertEqual((params["mode"], params["after_round"], params["cross_slot_pool"]), (mode, 1, True))
                self.assertEqual(params["noise_scale"], 0. if args else None)
                self.assertEqual(report["interventions"]["changed_readout"], 0)
            local = evaluate_cli("local-color")["perturbation"]
            self.assertEqual((local["mode"], local["after_round"]), ("symbolic_color_restart", 0))
            natural = evaluate_cli("natural-color")["perturbation"]
            self.assertEqual((natural["mode"], natural["donor_filter"]), ("natural_color_swap", "solved_graph"))
            paired = evaluate_cli("paired-swap", "--compare", str(ckpt))
            self.assertEqual(paired["perturbation"]["mode"], "semantic_swap")
            self.assertIn("common", paired["coverage"])

    def test_one_hop_handover_can_hide_a_required_distance_update(self):
        from graph_tasks.intervention import Planned
        from loop_grid.corruption import Swap

        # Two paths s--u--v differ only in w(s,u). A substitution at u makes
        # the messages available to v identical on pass two, despite two labels.
        task = WeightedPath(edge_max=3)
        edges = torch.tensor([[[1, 0], [0, 2], [1, 0]]]).expand(2, -1, -1)
        weights = torch.tensor([[[3, 0], [3, 1], [1, 0]], [[1, 0], [1, 1], [1, 0]]])
        start = torch.tensor([[0, task.infinity, task.infinity]]).expand(2, -1)
        g = Graph(edges, weights, start, start == 0, torch.zeros_like(start).float())
        _, trace = task.oracle(g, 2)
        self.assertEqual(trace[1, :, 2].tolist(), [4, 2])
        mask = torch.zeros_like(start, dtype=torch.bool)
        mask[0, 1] = True
        swap = Planned(Swap(1, mask, mask, torch.ones_like(start)))
        model = GraphLoop(task, ModelConfig(12, 2))
        for channel in ("continuous", "discrete"):
            logits = model(g, 2, channel, swap)
            torch.testing.assert_close(logits[1, 0, 2], logits[1, 1, 2])

    def test_label_histogram_and_graph_strata(self):
        cfg = Config(WeightedPath(), ModelConfig(12, 2), 2, 3, steps=2, batch_size=8)
        model, stats = train(cfg, "continuous", "normal", "cpu")
        counts = stats["training_label_counts"]
        self.assertEqual(sum(counts), 2*8*3*3)
        self.assertEqual(counts[0], 0)  # source was excluded from the loss
        r = evaluate(model, cfg, "continuous", 3, 4, 2, "dev", "cpu", swapped=True,
                     label_counts=counts, min_frequency=sum(counts)+1)
        for row in r["clean"]:
            self.assertEqual(row["in_frequent_graphs"], 0)
            self.assertIsNone(row["in_frequent_graph_solved_rate"])
            self.assertEqual(row["out_frequent_graphs"], 16)
            self.assertEqual(row["in_id_bound_nodes"]+row["out_id_bound_nodes"], row["nodes"])
            self.assertEqual(row["graph_solved_rate"], row["solved_graphs"]/16)
        for x in r["regional_errors"]:
            self.assertEqual(x["dirty_wrong"]-x["clean_wrong"], x["new_errors"]-x["errors_removed"])

    def test_natural_color_cohorts_use_intact_and_matched_substitution(self):
        n, b = 4, 9
        neighbors = torch.tensor([[1,3], [0,2], [1,3], [0,2]]).expand(b,-1,-1)
        ids = (torch.arange(n).remainder(2)[None, :] + torch.arange(b)[:, None]) % 3
        graph = Graph(neighbors, torch.ones_like(neighbors), torch.full_like(ids,3),
                      torch.zeros_like(ids,dtype=torch.bool), ids.float())
        instance = Instance(graph, ids, None)
        class Echo(torch.nn.Module):
            def forward(self, g, rounds, channel, intervention=None):
                state = g.priority.long()
                writes = []
                for t in range(1, rounds+1):
                    writes.append(F.one_hot(state, 3).float())
                    if intervention is not None and t == intervention.after_round:
                        state = intervention.plan(state).replace(state)
                return torch.stack(writes)
        cfg = Config(Coloring(), ModelConfig(), n, 3, batch_size=b)
        with patch.object(Coloring, "sample", return_value=instance):
            result = paired_probe({"C":(Echo(),"continuous"), "D":(Echo(),"continuous")}, cfg, n, 3, 1,
                                  "dev", "cpu", natural_color=True, boundary=1)
        self.assertEqual(result["coverage"]["common"]["rate"], 1.)
        for row in result["results"]:
            self.assertEqual(row["identity_retained"], b)
            self.assertEqual(row["unrelated_different_from_intact"], 0)
            self.assertEqual(row["solved"], 0 if row["arm"] == "conflict" else b)

    def test_grid_topology_and_dijkstra(self):
        task = WeightedPath()
        for side in (2, 4, 6):
            batch = task.sample(side, 2, 4, cpu(99))
            g = batch.graph
            for b in range(4):
                edges = [dict((int(v), int(w)) for v, w in zip(vs, ws) if w)
                         for vs, ws in zip(g.neighbors[b], g.weights[b])]
                self.assertEqual(sum(map(len, edges)), 4 * side * (side - 1))
                for u, adjacent in enumerate(edges):
                    for v, weight in adjacent.items():
                        self.assertEqual(abs(u % side - v % side) + abs(u // side - v // side), 1)
                        self.assertEqual(edges[v][u], weight)
                source = g.fixed[b].nonzero().item()
                dist = [float("inf")] * len(edges)
                dist[source] = 0
                queue = [(0, source)]
                while queue:
                    dv, v = heapq.heappop(queue)
                    if dv == dist[v]:
                        for u, cost in edges[v].items():
                            if dv + cost < dist[u]:
                                dist[u] = dv + cost
                                heapq.heappush(queue, (dist[u], u))
                self.assertEqual(batch.solution[b].tolist(), dist)
        with self.assertRaises(ValueError):
            WeightedPath(max_distance=8).validate(6)

    def test_synchronous_improvements_and_hold(self):
        task = WeightedPath(edge_max=5, max_distance=20)
        # 0 -> 1 is expensive; 0 -> 2 -> 3 -> 1 becomes available at t=3.
        g = Graph(torch.tensor([[[1, 2], [0, 3], [0, 3], [1, 2]]]),
                  torch.tensor([[[5, 1], [5, 1], [1, 1], [1, 1]]]),
                  torch.tensor([[0, 21, 21, 21]]), torch.tensor([[True, False, False, False]]),
                  torch.zeros(1, 4))
        final, trace = task.oracle(g, 5)
        self.assertEqual(trace[:, 0].tolist(), [[0, 5, 1, 21], [0, 5, 1, 2], [0, 3, 1, 2],
                                               [0, 3, 1, 2], [0, 3, 1, 2]])
        torch.testing.assert_close(task.oracle(g, 1)[0], final)
        problem = Instance(g, final, trace)
        first = task.round_counts(problem, 0, g.initial, g.initial)
        self.assertEqual((first["finite_nodes"], first["finite_correct"]), (2, 0))
        self.assertEqual((first["infinity_nodes"], first["infinity_correct"]), (1, 1))
        self.assertEqual(task.scores(first)["step_accuracy"], 1 / 3)
        clean = task.round_counts(problem, 2, trace[2], trace[1])
        self.assertEqual(task.scores(clean)["finite_step_accuracy"], 1)
        self.assertIsNone(task.scores(clean)["infinity_step_accuracy"])
        self.assertEqual((clean["updates"], clean["ready_updates"], clean["threatened"]), (1, 1, 0))
        damaged = trace[1].clone()
        damaged[0, 3] = task.infinity
        counts = task.round_counts(problem, 2, trace[2], damaged)
        self.assertEqual(counts["ready_updates"], 0)
        self.assertGreater(counts["threatened"], 0)
        self.assertEqual(counts["threatened"], counts["threatened_correct"])

    def test_coloring_witness_clues_and_alternatives(self):
        for density in (0.0, 0.4, 1.0):
            task = Coloring(edge_probability=density)
            instance = task.sample(11, 4, 12, cpu(13))
            g, sol = instance.graph, instance.solution
            self.assertTrue((task.conflicts(g, sol) == 0).all())
            self.assertTrue((g.initial[g.fixed] == sol[g.fixed]).all())
            self.assertTrue((g.initial[~g.fixed] == task.colors).all())
            for b in range(12):
                reached = {0}
                for _ in range(10):
                    reached |= {int(v) for i in reached for v in g.neighbors[b, i][g.weights[b, i].bool()]}
                self.assertEqual(len(reached), 11)
            # Constraint supervision has no dependence on a reference color label.
            logits = torch.randn(2, 12, 11, task.colors, requires_grad=True)
            loss = task.loss(logits, instance)
            torch.testing.assert_close(loss, task.loss(logits, replace(instance, solution=(sol + 1) % task.colors)))
            loss.backward()
            self.assertGreater(logits.grad.abs().sum().item(), 0)
            self.assertEqual(logits.grad[:, g.fixed].abs().sum().item(), 0)

    def test_one_actual_semantic_error_per_graph(self):
        for task, size in ((WeightedPath(), 3), (Coloring(), 10)):
            instance = task.sample(size, 4, 32, cpu(123))
            ids = instance.trace[1] if instance.trace is not None else instance.solution
            event = Intervention(task, instance, 4, 1., cpu(45), after_round=2)
            swap = event.plan(ids)
            changed = swap.replace(ids)
            self.assertGreater(swap.applied.sum().item(), 0)
            self.assertTrue((swap.requested.sum(-1) == 1).all())
            self.assertFalse((swap.applied & instance.graph.fixed).any())
            torch.testing.assert_close(changed != ids, swap.applied)
            if isinstance(task, Coloring):
                self.assertTrue((task.conflicts(instance.graph, changed)[swap.applied] > 0).all())
            else:
                self.assertTrue((changed[swap.applied] != instance.trace[1][swap.applied]).all())
            self.assertFalse(event.plan(torch.zeros_like(ids)).applied.any())

    def test_permutation_and_cross_round_gradients(self):
        task = Coloring()
        g = task.sample(8, 2, 3, cpu(12)).graph
        order = torch.tensor([6, 4, 2, 0, 7, 5, 3, 1])
        permuted = Graph(order.argsort()[g.neighbors[:, order]], g.weights[:, order],
                         g.initial[:, order], g.fixed[:, order], g.priority[:, order])
        for channel, gradient, linked in (("discrete", "full", False), ("continuous", "full", True),
                                          ("continuous", "detach", False)):
            model = GraphLoop(task, ModelConfig(16, 2, gradient))
            writes = []
            handle = model.readout.register_forward_pre_hook(lambda _, args: writes.append(args[0]))
            logits = model(g, 2, channel)
            handle.remove()
            grad, = torch.autograd.grad(logits[-1, :, :, 0].sum(), writes[0], allow_unused=True)
            self.assertEqual(grad is not None and grad.abs().sum().item() > 0, linked)
            torch.testing.assert_close(model(permuted, 2, channel), logits[:, :, order], atol=1e-5, rtol=1e-5)

    def test_coloring_repair_probe_and_no_legal_alternative(self):
        class Echo(torch.nn.Module):
            def forward(self, graph, rounds, channel, start):
                return F.one_hot(start, 3).float().expand(rounds, -1, -1, -1)

        for n, p, has_pairs in ((3, 1., False), (8, 0., True)):
            task = Coloring(edge_probability=p, clue_fraction=0)
            cfg = Config(task, ModelConfig(8, 2), n, 2, batch_size=8)
            report = local_color_probe(Echo(), cfg, "continuous", n, 1, 1, "dev", "cpu")
            self.assertEqual(report["conflict"][0]["eligible_graphs"], 8)
            self.assertEqual(report["conflict"][0]["locally_valid"], 0)
            self.assertEqual(report["intact"][0]["globally_valid"], 8)
            c = report["legal_change"][0]
            self.assertEqual(c["eligible_graphs"] > 0, has_pairs)
            self.assertEqual(c["eligible_graphs"], c["globally_valid"])

    def test_four_conditions_same_weights_on_larger_graphs(self):
        for task, size, larger in ((WeightedPath(max_distance=20), 2, 4), (Coloring(), 6, 10)):
            cfg = Config(task, ModelConfig(12, 2), size, 3, steps=1, batch_size=6, eval_batches=1)
            for channel in ("discrete", "continuous"):
                for training in ("normal", "self_correction"):
                    model, stats = train(cfg, channel, training, "cpu")
                    self.assertTrue(0 <= stats["last_batch_loss"] < 100)
                    self.assertGreater(stats["last_grad_norm"], 0)
                    self.assertEqual(stats["max_grad_norm"], stats["last_grad_norm"])
                    report = evaluate(model, cfg, channel, larger, 4, 1, "dev", "cpu", swapped=True)
                    self.assertEqual(len(report["clean"]), 4)
                    self.assertEqual(len(report["swapped"]), 4)
                    self.assertEqual(set(report["completion"]), {"clean", "swapped"})
                    clone = GraphLoop(task, cfg.model)
                    clone.load_state_dict(model.state_dict())
                    self.assertEqual(evaluate(clone, cfg, channel, larger, 4, 1, "dev", "cpu", swapped=True), report)

    def test_whole_graph_completion_loss_and_recovery(self):
        # Columns are graphs; the third graph first succeeds at the last observation.
        success = torch.tensor([[1, 0, 0, 0, 1], [0, 1, 0, 0, 1],
                                [1, 1, 0, 0, 1], [1, 0, 1, 0, 1]], dtype=torch.bool)
        for task, size in ((WeightedPath(), 3), (Coloring(clue_fraction=0), 6)):
            cfg = Config(task, ModelConfig(8, 2), size, 4, batch_size=5)
            instance = task.sample(size, 4, 5, cpu(21))
            if isinstance(task, Coloring):
                good = (instance.solution + 1) % task.colors  # different valid coloring
                bad = torch.zeros_like(good)
            else:
                good, bad = instance.solution, instance.graph.initial
            ids = torch.where(success.unsqueeze(-1), good, bad)

            class Scripted(torch.nn.Module):
                def forward(self, graph, rounds, channel, event):
                    return F.one_hot(ids[:rounds], task.vocab).float()

            with patch.object(type(task), "sample", return_value=instance):
                summary = evaluate(Scripted(), cfg, "continuous", size, 4, 2, "id", "cpu")["completion"]["clean"]
                one = evaluate(Scripted(), cfg, "continuous", size, 1, 1, "id", "cpu")["completion"]["clean"]
            expected = [(1, 2), (2, 4), (4, None), (None, None), (1, None)] * 2
            self.assertEqual([(g["first_solved_round"], g["first_lost_round"]) for g in summary["by_graph"]], expected)
            self.assertEqual(summary["first_solved_counts"], [4, 2, 0, 2])
            self.assertEqual(summary["never_solved_rate"], 0.2)
            self.assertEqual(summary["observed_after_first_solve"], 6)
            self.assertEqual(summary["loss_rate_after_solving"], 2 / 3)
            self.assertIsNone(one["loss_rate_after_solving"])

    def test_nonfinite_gradient_stops_before_optimizer_step(self):
        cfg = Config(WeightedPath(), ModelConfig(8, 2), 2, 2, steps=1, batch_size=2)
        original_loss = WeightedPath.loss

        def with_nan_gradient(task, logits, instance):
            logits.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            return original_loss(task, logits, instance)

        with patch.object(WeightedPath, "loss", with_nan_gradient), patch.object(torch.optim.AdamW, "step") as step:
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite gradient norm at step 1"):
                train(cfg, "continuous", "normal", "cpu")
            step.assert_not_called()

    def test_one_graph_clean_eval_and_donor_requirement(self):
        cfg = Config(WeightedPath(), ModelConfig(8, 2), 3, 3, batch_size=1)
        cfg.validate()
        m = GraphLoop(cfg.task, cfg.model)
        clean = evaluate(m, cfg, "continuous", 4, 1, 1, "dev", "cpu")
        self.assertEqual(clean["clean"][0]["nodes"], 15)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            evaluate(m, cfg, "continuous", 4, 2, 1, "dev", "cpu", swapped=True)


if __name__ == "__main__":
    unittest.main()
