"""Server-side protocol checks without ML dependencies, simulation or a GPU."""
import csv
import itertools
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from rolling import A, B, FIELDS, Planner, Rolling, first_action, normalize, phase_at


class Planning(unittest.TestCase):
    def test_switch_penalty_and_terminal_step(self):
        rates = [{A: 1., B: .8}]*3
        self.assertEqual(first_action(A, rates[:1], {A: .3, B: .3}), A)
        self.assertEqual(first_action(A, rates, {A: .3, B: .3}), B)
        self.assertEqual(first_action(A, rates, {A: 1., B: .3}), A)
        self.assertEqual(first_action(B, [], {A: 1., B: .3}), B)

    def test_dynamic_program_matches_enumeration(self):
        costs = [{A: .7, B: .5}, {A: 1., B: .3}, {A: .25, B: 1.}, {A: .4, B: .6}]
        penalties = {A: .18, B: .11}
        for n in range(1, len(costs)+1):
            for state in (A, B):
                paths = list(itertools.product((A, B), repeat=n))
                def cost(path):
                    total, prev = 0., state
                    for i, cur in enumerate(path):
                        total += costs[i][cur] + (prev != cur)*penalties[prev]
                        prev = cur
                    return total
                first = first_action(state, costs[:n], penalties)
                self.assertAlmostEqual(min(map(cost, paths)),
                                       min(cost(p) for p in paths if p[0] == first))

    def test_no_scenario_oracle(self):
        baseline = normalize(dict(policy='mpc'))
        shift = normalize(dict(policy='mpc', scenario='shift', delay_ms=50))
        self.assertEqual([j for j in range(16) if phase_at(shift, j, 16) == 'helper_delay'],
                         [5, 6, 7, 8, 9])
        def follow(cfg):
            model = Planner(cfg)
            layout, actions = A, []
            for i in range(1, 17):
                layout, reason, horizon = model.choose(layout, i, 16-i, .95 if layout == A else 1.,
                                                      .6, .4, 0 if i <= 2 else 128)
                actions.append((layout, reason, horizon))
            return actions
        a = follow(baseline)
        self.assertEqual(a, follow(shift))
        self.assertEqual([item[0] for item in a[:3]], [A, A, B])
        self.assertIn('probe', [item[1] for item in a])
        self.assertEqual(a[-1][1], 'end')

    def test_bad_configs(self):
        for raw in (dict(policy='foo'), dict(policy='mpc', window=1024),
                    dict(policy='mpc', scenario='shift', delay_ms=0),
                    dict(policy='mpc', switch_prior_s=float('inf')),
                    dict(policy='reactive', future_timing=[1, 2]),
                    dict(policy='fixed_a', reserve_mib=-1)):
            with self.assertRaises(ValueError):
                normalize(raw)


class Boundary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.base = NS(models=[None, (NS(index=2),)], helper_slept=0., set_helper=Mock())
        self.learner = NS(device=NS(index=3), prepare_helper=Mock(), set_helper=Mock())
        self.cuda = Mock()
        self.cuda.device_count.return_value = 4
        self.cuda.mem_get_info.return_value = (8192*1024**2, 16384*1024**2)
        self.t = 0.
        def clock():
            self.t += .001
            return self.t
        patched_clock = patch('rolling.clock', clock)
        patched_clock.start()
        self.addCleanup(patched_clock.stop)

    def setup_runtime(self, policy='mpc', ppo=False):
        # Hashable mock device for roles[helper].
        self.base.models[1] = (Mock(index=2),)
        args = NS(out=self.out, rolling_config=normalize(dict(policy=policy)), steps=3072)
        if ppo:
            args.rollout_size = 512
        with patch.dict(sys.modules, torch=NS(cuda=self.cuda)):
            controller = Rolling(args, self.base, self.learner, {})
        controller.begin(0.)
        return controller

    def finish(self, r, i, events, pending=0):
        self.t += 1.
        count = i*32 if r.ppo else max(0, i-2)*128
        r.finish(cycle=32*i-1, version=i if r.ppo else count//8, updates=count, pending=pending,
                 collect_s=.65, learn_s=.35, wait_s=.2, events=events)

    def test_dynamic_window_log_and_resident_selection(self):
        r, events = self.setup_runtime(), []
        for i in range(1, 7):
            self.finish(r, i, events)
        with r.path.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), FIELDS)
        self.assertEqual([int(row['updates']) for row in rows], [0, 0, 128, 128, 128, 128])
        self.assertEqual(rows[2]['next_layout'], B)
        self.assertEqual(rows[3]['layout'], B)
        summary = r.summary()
        self.assertGreater(summary['switch_s'], 0)
        self.assertEqual(len(events), 6 + summary['switches'])
        self.assertEqual(self.cuda.synchronize.call_count, 6*(1 + summary['switches']))
        self.learner.prepare_helper.assert_called_once()
        self.base.set_helper.assert_any_call(False)
        self.learner.set_helper.assert_any_call(True)
        for x, y in zip(rows, rows[1:]):
            self.assertEqual(x['next_layout'], y['layout'])
            self.assertLessEqual(float(x['end_s']) + float(x['decision_s']) + float(x['switch_s']),
                                 float(y['start_s']) + 1e-9)

    def test_fixed_control_includes_every_boundary(self):
        r, events = self.setup_runtime('fixed_b', ppo=True), []
        for i in range(1, 7):
            self.finish(r, i, events)
        self.assertEqual(r.summary()['switches'], 0)
        self.assertEqual(len(events), 6)
        self.assertEqual(r.layout, B)

    def test_memory_gate_and_incomplete_debt(self):
        r = self.setup_runtime()
        with self.assertRaises(RuntimeError):
            self.finish(r, 1, [], pending=1)
        self.cuda.mem_get_info.return_value = (1024**3, 16384*1024**2)
        with self.assertRaisesRegex(RuntimeError, 'reserve'):
            self.finish(r, 1, [])
        self.assertEqual(r.completed, 0)


if __name__ == '__main__':
    unittest.main()
