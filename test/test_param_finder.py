"""Standalone calibration tests: loops, locks, resume, scoring, real SNN replay."""
import importlib.util
import csv
import itertools
import json
from pathlib import Path
import signal
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "param_finder", Path(__file__).resolve().parents[1] / "bindsnet" / "param-finder.py")
finder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(finder)


def config():
    args = finder.parser().parse_args([
        "--scaler-grid", "0,0.5", "--motor-inhibition-grid=-0.5,0",
        "--trace-grid", "20", "--decay-grid", "20", "--n-pc", "6",
        "--n-ac", "8", "--mc-pop", "2", "--windows", "2", "--validation-windows", "3",
        "--window-ms", "20", "--threads", "1"])
    return finder.make_config(args)


def metric(passed=True):
    return dict(fitness=1.0 if passed else 0.0, active_fraction=.5 if passed else 0.,
                active_percent=50. if passed else 0., active_mean=8. if passed else 0.,
                all_neuron_mean=4. if passed else 0., active_rmse=0., windows=2)


class FakeEvaluator:
    def __init__(self, cfg, validation=True, interrupt=False):
        self.cfg, self.validation, self.interrupt = cfg, validation, interrupt
        self.calls = []

    def evaluate(self, params, stage_index, phase="search"):
        self.calls.append((dict(params), stage_index, phase))
        if self.interrupt:
            self.interrupt = False
            signal.raise_signal(signal.SIGTERM)
        results = {}
        for layer, keys in finder.STAGES[:stage_index + 1]:
            expected = {key: self.cfg["grids"][key][-1] for key in keys}
            passed = all(params[k] == v for k, v in expected.items())
            results[layer] = metric(passed and (self.validation or phase != "validation"))
        return results


class GridSearchTests(unittest.TestCase):
    def test_decimal_steps_and_nested_order(self):
        self.assertEqual(finder.values("0:1:0.5"), [0., .5, 1.])
        self.assertEqual(finder.values("20:100:20"), [20., 40., 60., 80., 100.])
        cfg = config()
        cfg["grids"]["pc_a_tc_trace"] = [20., 40.]
        cfg["grids"]["pc_a_tc_decay"] = [20., 60.]
        keys = finder.STAGES[0][1]
        expected = list(itertools.product(*(cfg["grids"][key] for key in keys)))
        actual = [tuple(finder.grid_candidate(cfg, 0, i, finder.BASELINE)[k] for k in keys)
                  for i in range(len(expected))]
        self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            finder.values("0:1:0.3")

    def test_resume_preserves_locks_and_has_no_repeated_search_candidates(self):
        cfg = config()
        evaluator = FakeEvaluator(cfg)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(finder.run_search(cfg, root, evaluator, max_evaluations=1), 0)
            self.assertEqual(json.loads((root / "checkpoint.json").read_text())["next_index"], 1)
            self.assertEqual(finder.run_search(cfg, root, evaluator, resume=True), 0)
            saved = json.loads((root / "locked_parameters.json").read_text())
            self.assertTrue(saved["complete"])
            self.assertEqual([r["stage"] for r in saved["stages"]], [s[0] for s in finder.STAGES])
            for params, stage, phase in evaluator.calls:
                for _, keys in finder.STAGES[:stage]:
                    for key in keys:
                        self.assertEqual(params[key], cfg["grids"][key][-1])
            records = [json.loads(line) for line in (root / "evaluations.jsonl").read_text().splitlines()]
            searches = [(r["stage"], r["index"]) for r in records if r["phase"] == "search"]
            self.assertEqual(len(searches), len(set(searches)))
            self.assertEqual(len(searches), 16)
            self.assertEqual(saved["params"]["pc_a_tc_trace"], 20.)
            with (root / "evaluations.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(json.loads(rows[-1]["params"]), saved["params"])

    def test_exhaustion_and_failed_validation_do_not_advance(self):
        cfg = config()
        evaluator = FakeEvaluator(cfg, validation=False)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(finder.run_search(cfg, Path(directory), evaluator), 2)
            state = json.loads((Path(directory) / "checkpoint.json").read_text())
            self.assertEqual(state["stage"], 0)
            self.assertEqual(state["locked"], [])
            self.assertEqual(state["status"], "exhausted")

    def test_sigterm_checkpoints_and_config_changes_are_rejected(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(finder.run_search(cfg, root, FakeEvaluator(cfg, interrupt=True)), 130)
            state = json.loads((root / "checkpoint.json").read_text())
            self.assertEqual(state["next_index"], 1)
            self.assertEqual(state["status"], "interrupted")
            changed = dict(cfg, target_spikes=7.)
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                finder.run_search(changed, root, FakeEvaluator(changed), resume=True)


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.cfg = config()
        cls.evaluator = finder.Evaluator(cls.cfg, 1)

    def test_per_neuron_and_per_window_scoring(self):
        counts = self.torch.tensor([[0., 0., 8., 8.], [0., 0., 1., 1.]])
        m = finder.score_counts(counts, self.cfg)
        self.assertAlmostEqual(m["fitness"], (1 + .234375) / 2)
        self.assertEqual(m["active_fraction"], .5)
        self.assertEqual(m["active_mean"], 4.5)
        # Quiet and saturated windows cannot balance into a perfect score.
        m = finder.score_counts(self.torch.tensor([[0., 0.], [8., 8.]]), self.cfg)
        self.assertEqual(m["fitness"], 0.)

    def test_all_network_stages_replay_deterministically_with_frozen_weights(self):
        for stage in range(4):
            params = dict(finder.BASELINE)
            first = self.evaluator.evaluate(params, stage)
            second = self.evaluator.evaluate(params, stage)
            self.assertEqual(first, second)
            self.assertIn(finder.STAGES[stage][0], first)
            self.assertTrue(all(0 <= m["fitness"] <= 1 for m in first.values()))
        # Modifying PC_T settings cannot change PC_A's locked activity.
        original = self.evaluator.evaluate(dict(finder.BASELINE), 3)
        params = dict(finder.BASELINE, s_gc_pc2=7., pc_t_tc_decay=100.)
        changed = self.evaluator.evaluate(params, 3)
        self.assertEqual(original["PC_A"], changed["PC_A"])
        # tc_trace really is inert with these frozen connections.
        params = dict(finder.BASELINE, pc_a_tc_trace=100.)
        self.assertEqual(self.evaluator.evaluate(params, 0),
                         self.evaluator.evaluate(dict(finder.BASELINE), 0))
        net = self.evaluator.network(dict(finder.BASELINE), 3, 2)
        self.assertFalse(net.learning)
        self.assertLessEqual(net.connections[("MC", "MC")].w.max().item(), 0.)


if __name__ == "__main__":
    unittest.main()
