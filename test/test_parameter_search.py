import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bindsnet.parameter_search import Axis, SearchPaused, bisect_axis, calibrate


class BisectionTests(unittest.TestCase):
    def test_increasing_and_decreasing_responses_have_logarithmic_calls(self):
        for increasing in (True, False):
            calls = []
            def evaluate(params):
                calls.append(params['x'])
                response = params['x'] / 100 if increasing else 1 - params['x'] / 100
                return dict(params=params, metrics=dict(active_fraction=response,
                                                       fitness=1 - abs(response - .371)))
            axis = Axis('x', 0, 100, .1, 'active_fraction', .371, 1e-8)
            result = bisect_axis({'x': 0}, axis, evaluate)
            self.assertAlmostEqual(result['metrics']['active_fraction'], .371)
            self.assertLessEqual(len(calls), 3 + math.ceil(math.log2(axis.size)))
            self.assertEqual(len(calls), len(set(calls)))

    def test_nonmonotonic_and_unbracketed_responses_are_reported(self):
        axis = Axis('x', 0, 10, 1, 'active_fraction', .8, .01)
        def evaluate(params):
            return dict(params=params, metrics=dict(active_fraction=1 - abs(params['x'] - 5) / 5, fitness=.1))
        with self.assertLogs(level='WARNING') as log:
            bisect_axis({'x': 0}, axis, evaluate)
        self.assertIn('NON_MONOTONIC', str(log.output))
        def constant(params):
            return dict(params=params, metrics=dict(active_fraction=0., fitness=0.))
        with self.assertLogs(level='WARNING') as log:
            bisect_axis({'x': 0}, axis, constant)
        self.assertIn('UNBRACKETED', str(log.output))

    def test_stage_locking_checkpoint_resume_and_validation(self):
        cfg = dict(target_spikes=8., active_tolerance=.01, spike_tolerance=1., min_fitness=.9, search_passes=3)
        stages = [(name, [Axis(key, 0, 1, .1, 'active_fraction', .5, .001)])
                  for name, key in [('PC_A', 'x'), ('PC_T', 'y')]]
        calls = []
        def evaluate(params, layer, phase):
            calls.append((layer, phase, tuple(sorted(params.items()))))
            if layer == 'PC_T':
                self.assertEqual(params['x'], .5)
            active = params['x' if layer == 'PC_A' else 'y']
            return dict(active_fraction=active, mean_spikes_active=8., mean_spikes_all=8 * active,
                        fitness=1 - 2 * abs(active - .5))
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(calibrate(stages, {'x': 0, 'y': 0}, cfg, evaluate, directory, max_evaluations=1), 0)
            self.assertEqual(calibrate(stages, {'x': 0, 'y': 0}, cfg, evaluate, directory, resume=True), 0)
            state = json.loads((Path(directory) / 'checkpoint.json').read_text())
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(state['params'], {'x': .5, 'y': .5})
            self.assertEqual(len(calls), len(set(calls)))
            with self.assertRaisesRegex(ValueError, 'Configuration changed'):
                calibrate(stages, {'x': 0, 'y': 0}, dict(cfg, target_spikes=7.), evaluate, directory, resume=True)

    def test_failed_validation_does_not_lock_or_advance(self):
        cfg = dict(target_spikes=8., active_tolerance=.1, spike_tolerance=1., min_fitness=.8, search_passes=2)
        stages = [('PC_A', [Axis('x', 0, 1, .1, 'active_fraction', .5, .01)])]
        def evaluate(params, layer, phase):
            return dict(active_fraction=params['x'], mean_spikes_active=8. if phase == 'search' else 0.,
                        mean_spikes_all=0., fitness=1 - 2 * abs(params['x'] - .5))
        with tempfile.TemporaryDirectory() as directory, self.assertLogs(level='WARNING'):
            self.assertEqual(calibrate(stages, {'x': 0}, cfg, evaluate, directory), 2)
            state = json.loads((Path(directory) / 'checkpoint.json').read_text())
            self.assertEqual(state['locked'], [])
            self.assertEqual(state['status'], 'target_not_reached')


class ReusedNetworkTests(unittest.TestCase):
    def test_actual_file_reuses_neurons_connections_monitors_and_fixed_weights(self):
        source = Path(__file__).resolve().parents[1] / 'bindsnet' / 'param-finder1.py'
        spec = importlib.util.spec_from_file_location('review_binary_param_finder', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.args.gpu = False
        module.DEVICE = module.torch.device('cpu')
        module.args.n_pc = 4
        module.args.ac = 4
        module.args.mc_pop = 1
        module.args.tst_eps = 1
        module.args.steps = 2
        module.args.granularity = 10
        module.args.threads = 1
        module.torch.set_num_threads(1)
        stages, baseline, cfg = module.search_settings()
        def controller(stages, baseline, cfg, evaluate, directory, **kwargs):
            closure = dict(zip(evaluate.__code__.co_freevars, [c.cell_contents for c in evaluate.__closure__]))
            net = closure['net']
            layers = {name: id(layer) for name, layer in net.layers.items()}
            connections = {key: id(value) for key, value in net.connections.items()}
            monitors = {key: id(value) for key, value in net.monitors.items()}
            for name, monitor in net.monitors.items():
                self.assertIs(monitor.obj, net.layers[name])
            original = evaluate(baseline, 'PC_A', 'search')
            changed = dict(baseline, s_gc_pc1=5., pc_a_tc_decay=60.)
            evaluate(changed, 'PC_A', 'search')
            self.assertAlmostEqual(net.layers['PC_A'].tc_decay.item(), 60.)
            self.assertAlmostEqual(net.layers['PC_A'].decay.item(), math.exp(-1 / 60), places=6)
            self.assertEqual(original, evaluate(baseline, 'PC_A', 'search'))
            self.assertEqual(layers, {name: id(layer) for name, layer in net.layers.items()})
            self.assertEqual(connections, {key: id(value) for key, value in net.connections.items()})
            self.assertEqual(monitors, {key: id(value) for key, value in net.monitors.items()})
            self.assertTrue(all(not layer.learning for layer in net.layers.values()))
            self.assertEqual(net.layers['PC_A'].tc_trace.item(), 20.)
            self.assertLessEqual(closure['feature_parameters']['s_inhib_mc'].value.max().item(), 0.)
            # A stop request interrupts before another environment decision.
            with self.assertRaises(SearchPaused):
                module.runSimulator(net, closure['environment'], closure['spikes'], 1,
                    closure['W_grid'], closure['peak'], closure['feat_ac_mc'], gran=10,
                    calibration=True, stop_requested=lambda: True, render_replays=False)
            return 0
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            module.OUT_FILE_PATH = directory + '/'
            with patch.object(module, 'calibrate', controller):
                self.assertEqual(module.build_and_search(stages, baseline, cfg, Path(directory)), 0)


if __name__ == '__main__':
    unittest.main()
