import contextlib
import ast
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from GA_utils_activity import average_activity_reports, record_best_activity


def measurement(active=0.5, spikes=8.0):
    return {
        "active_fraction": active, "mean_spikes_active": spikes,
        "mean_spikes_all": active * spikes, "fitness": 1.0,
        "target_active": 0.5, "target_spikes": 8.0, "windows": 10,
    }


def candidate(fitness, active=0.5, spikes=8.0):
    return {"fitnessScore": fitness, "param": {"scaler_gc_pc1": [3.0]},
            "layer_activity": {"PC_A": measurement(active, spikes)}}


class ActivityHistoryTests(unittest.TestCase):
    def test_repeat_metrics_match_mean_fitness_weighting(self):
        first = measurement(0.2, 2)
        second = measurement(0.8, 10)
        second["windows"] = 30
        result = average_activity_reports([{"PC_A": first}, {"PC_A": second}])["PC_A"]
        self.assertAlmostEqual(result["active_fraction"], 0.5)
        self.assertEqual(result["mean_spikes_active"], 6)
        self.assertEqual(result["windows"], 40)
        self.assertEqual(result["evaluations"], 2)

    def test_missing_repeat_metrics_are_not_invented(self):
        self.assertEqual(average_activity_reports([{"PC_A": measurement()}, {}]), {})
        self.assertEqual(average_activity_reports([]), {})

    def test_best_across_agents_and_generations_and_plots(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(path=directory, epoch=0, agent_counter=0,
                                   agent_idx=0, num_of_agents=2, evolutionTarget=1)
            record_best_activity(args, [candidate(0.3, 0.2, 2), candidate(0.8, 0.4, 6)])
            path = Path(directory)
            record = json.loads((path / "best_gene_activity.json").read_text())["0:0"]
            self.assertFalse(record["complete"])
            self.assertEqual(record["candidate_index"], 2)
            args.agent_idx = 1
            record_best_activity(args, [candidate(0.9, 0.6, 7)])
            # A retry updates the same generation, rather than appending a dot.
            record_best_activity(args, [candidate(0.9, 0.6, 7)])
            args.agent_counter = 1
            record_best_activity(args, [candidate(0.1, 0.1, 1)])
            history = json.loads((path / "best_gene_activity.json").read_text())
            self.assertEqual(len(history), 2)
            self.assertTrue(history["0:0"]["complete"])
            self.assertEqual(history["0:0"]["agent_idx"], 1)
            self.assertEqual(history["0:0"]["fitness"], 0.9)
            # Winner is per generation, not best-so-far across generations.
            self.assertEqual(history["0:1"]["fitness"], 0.1)
            with (path / "best_gene_activity.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(rows[0]["active_percent"]), 60)
            self.assertEqual(float(rows[0]["mean_spikes_active"]), 7)
            for name in ["best_gene_activity.png", "best_gene_spikes.png"]:
                self.assertTrue((path / "graphs" / name).read_bytes().startswith(b"\x89PNG"))

    def test_minimize_and_epoch_separation(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(path=directory, epoch=0, agent_counter=1,
                                   agent_idx=0, num_of_agents=1, evolutionTarget=-1)
            record_best_activity(args, [candidate(0.9), candidate(0.1)])
            args.epoch = 1
            record_best_activity(args, [candidate(0.4)])
            history = json.loads((Path(directory) / "best_gene_activity.json").read_text())
            self.assertEqual(set(history), {"0:1", "1:1"})
            self.assertEqual(history["0:1"]["fitness"], 0.1)

    def test_missing_metrics_of_winner_do_not_select_a_worse_gene(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(path=directory, epoch=0, agent_counter=0,
                                   agent_idx=0, num_of_agents=1, evolutionTarget=1)
            record_best_activity(args, [candidate(0.5), {"fitnessScore": 0.9}])
            record = json.loads((Path(directory) / "best_gene_activity.json").read_text())["0:0"]
            self.assertEqual(record["fitness"], 0.9)
            self.assertEqual(record["layer_activity"], {})

    def test_simulator_summary_matches_the_actual_scoring_accumulators(self):
        import torch
        source = Path(__file__).with_name("dot_tracingtask.py")
        tree = ast.parse(source.read_text())
        simulator = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                         and n.name == "runSimulator")
        window_loop = next(n for n in ast.walk(simulator) if isinstance(n, ast.For)
                           and isinstance(n.target, ast.Tuple)
                           and [v.id for v in n.target.elts] == ["name", "layer_spikes"])
        window_code = compile(ast.Module(body=window_loop.body, type_ignores=[]), str(source), "exec")
        ns = {"torch": torch, "name": "PC_A", "net": SimpleNamespace(layers={"PC_A": SimpleNamespace(n=4)}),
              "target_spikes": 8.0, "spike_sigma": 2.0}
        for key in ("layer_fitness_sums", "spike_mean_sums", "active_fraction_sums", "near_target_fraction_sums",
                    "active_spike_sums", "active_neuron_windows"):
            ns[key] = {"PC_A": 0.0}
        for counts in ([0, 0, 8, 8], [0, 0, 1, 1], [0, 0, 4, 12], [0, 0, 0, 0], [8, 8, 8, 8]):
            ns["layer_spikes"] = torch.arange(100)[:, None] < torch.tensor(counts)[None, :]
            exec(window_code, ns)
        start = next(i for i, n in enumerate(simulator.body) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "selected_layers" for t in n.targets))
        tail = ast.FunctionDef(name="finish", args=ast.arguments(
            posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=simulator.body[start:], decorator_list=[])
        ns.update({"LAYER_GCA": "GC_A", "LAYER_GCT": "GC_T", "LAYER_PCA": "PC_A",
                   "LAYER_PCT": "PC_T", "LAYER_AC": "AC", "LAYER_MC": "MC",
                   "reward_type": 2, "total_windows": 5, "activity_summary": {}, "replay_prefix": "test"})
        exec(compile(ast.fix_missing_locations(ast.Module(body=[tail], type_ignores=[])), str(source), "exec"), ns)
        with contextlib.redirect_stdout(io.StringIO()):
            fitness = ns["finish"]()
        m = ns["activity_summary"]["PC_A"]
        self.assertAlmostEqual(fitness, (
            1 + (2 * math.exp(-12.25) - 1) + (2 * math.exp(-4) - 1) - 1 - 1
        ) / 5, places=6)
        self.assertEqual(m["fitness"], fitness)
        self.assertAlmostEqual(m["active_fraction"], 0.5)
        self.assertAlmostEqual(m["mean_spikes_active"], 6.6)
        self.assertAlmostEqual(m["mean_spikes_all"], 3.3)
        self.assertEqual(m["windows"], 5)

        # Check the agreed reward examples using the actual window code.
        for counts, expected in (
            ([0, 0, 8, 8], 1.0),
            ([0, 0, 7, 7], 2 * math.exp(-0.25) - 1),
            ([0, 0, 9, 9], 2 * math.exp(-0.25) - 1),
            ([0, 0, 4, 4], 2 * math.exp(-4) - 1),
            ([0, 0, 12, 12], 2 * math.exp(-4) - 1),
            ([0, 0, 0, 8], 0.0),
            ([0, 0, 0, 0], -1.0),
            ([8, 8, 8, 8], -1.0),
        ):
            for key in ("layer_fitness_sums", "spike_mean_sums", "active_fraction_sums",
                        "near_target_fraction_sums", "active_spike_sums", "active_neuron_windows"):
                ns[key] = {"PC_A": 0.0}
            ns["layer_spikes"] = torch.arange(100)[:, None] < torch.tensor(counts)[None, :]
            exec(window_code, ns)
            self.assertAlmostEqual(ns["layer_fitness_sums"]["PC_A"], expected, places=6)
            self.assertTrue(-1 <= ns["layer_fitness_sums"]["PC_A"] <= 1)

        guard_ns = {"np": SimpleNamespace(isfinite=math.isfinite)}
        exec(compile(ast.Module(body=[simulator], type_ignores=[]), str(source), "exec"), guard_ns)
        for sigma in (0., -1., math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "spike_sigma"):
                guard_ns["runSimulator"](None, None, None, 1, None, None, None, spike_sigma=sigma)


if __name__ == "__main__":
    unittest.main()
