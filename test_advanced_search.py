"""Deterministic contract tests for the optimizer. No GPU or training required."""
import json
import math
from unittest import TestCase

import numpy as np

from advanced_search import (METHODS, _accept, _kernel, _propose_gp, _rank_and_crowding,
                             feasible, pareto, select, space, winner)


def reading(seconds=1., energy=5., upload=4., slack=.4):
    return dict(ok=True, seconds=seconds, energy_j=energy, upload_mib=upload,
                margins=dict(vram=slack, cpu=slack, link=slack))


class AdvancedSearch(TestCase):
    def test_domain(self):
        ppo, sac = space('ppo'), space('sac')
        self.assertEqual((len(set(ppo)), len(set(sac))), (36, 108))
        self.assertEqual({x[5] for x in ppo}, {0})
        self.assertEqual({x[5] for x in sac}, {8, 16, 32})
        self.assertTrue(all(x[1] == 2 or not x[2] for x in ppo + sac))
        with self.assertRaises(ValueError):
            space('ppo', ('0123', '0123'))
        with self.assertRaises(ValueError):
            space('sac', ('0012', '0123'))
        with self.assertRaises(ValueError):
            select('sa', ppo + sac, ppo[0], 5, lambda x: self.fail('invalid domain'))
        with self.assertRaises(ValueError):
            select('unknown', ppo, ppo[0], 1, lambda x: self.fail('invalid method'))

    def test_same_budget_start_and_determinism(self):
        grid = space('sac')
        start = ('211', 1, 0, 'fp32', '0123', 16)
        features = {x: (float(x[3]=='fp32'), .01*x[5]) for x in grid}
        for method in METHODS:
            with self.subTest(method=method):
                seen = []

                def measure(x):
                    self.assertNotIn(x, seen)
                    self.assertLess(len(seen), 12)
                    seen.append(x)
                    return reading(1+x[2], 3+x[1], 4 if x[3]=='fp32' else 1,
                                   -.1 if x[5]==32 else .1)

                history = select(method, grid, start, 12, measure, seed=71, features=features)
                self.assertEqual(len(seen), 12)
                self.assertEqual(seen, list(history))
                self.assertEqual(seen[0], start)
                self.assertIn(winner(history), pareto(history))
                seen.clear()
                repeated = select(method, grid, start, 12, measure, seed=71, features=features)
                self.assertEqual(list(repeated.items()), list(history.items()))

    def test_failure_costs_a_query(self):
        grid = space('ppo')[::3]
        bad = [dict(ok=False, reason='oom'), reading(seconds=math.nan),
               reading(energy=0.), reading(upload=math.inf), reading(slack=-math.inf),
               reading(seconds=.01, slack=-.1), reading(slack=0.)]
        for method in METHODS:
            responses = iter(bad)
            result = select(method, grid, grid[0], len(bad), lambda x: next(responses))
            self.assertEqual(len(result), len(bad))
            rows = list(result.values())
            self.assertFalse(any(feasible(m) for m in rows[:-1]))
            self.assertTrue(rows[-2]['ok'])
            self.assertTrue(feasible(rows[-1]))
            self.assertEqual(winner(result), list(result)[-1])
            json.dumps(list(result.values()), allow_nan=False)
            failed = select(method, grid, grid[0], 8, lambda x: dict(ok=False))
            self.assertIsNone(winner(failed))
            self.assertEqual(pareto(failed), [])

    def test_changed_constraint_schema_is_ineligible(self):
        grid = space('ppo')
        missing = reading()
        del missing['margins']['cpu']
        self.assertFalse(feasible(missing))
        m = reading(.2)
        m['margins']['other'] = .5
        responses = iter([reading(), m, reading(2.)])
        history = select('cbo', grid, grid[0], 3, lambda x: next(responses))
        self.assertEqual(winner(history), grid[0])
        self.assertFalse(list(history.values())[1]['ok'])

    def test_feasibility_changes_the_proposal(self):
        # The nearby and distant candidates have equal posterior mean. A
        # positive or negative resource margin reverses the constrained choice.
        a, near, far = space('ppo')[:3]
        index = {a: 0, near: 1, far: 2}
        kernel = np.asarray([[1., .8, 0.], [.8, 1., 0.], [0., 0., 1.]])

        def propose(m, constrained=True):
            return _propose_gp({a: m}, [near, far], index, kernel, constrained)

        self.assertEqual(propose(reading()), near)
        self.assertEqual(propose(reading(slack=-.4)), far)
        self.assertEqual(propose({'ok': False}), far)
        self.assertEqual(propose(reading(), False), far)

    def test_hardware_features(self):
        grid = space('ppo')
        base = _kernel(grid, None)
        probes = {x: (1. if i else 3., .2) for i, x in enumerate(grid)}
        adjusted = _kernel(grid, probes)
        self.assertLess(adjusted[0,1], base[0,1])
        self.assertTrue(np.allclose(np.diag(adjusted), 1.))
        self.assertTrue(np.allclose(adjusted, adjusted.T))
        self.assertGreaterEqual(np.linalg.eigvalsh(adjusted).min(), -1e-10)
        probes[grid[0]] = (np.nan, .2)
        with self.assertRaises(ValueError):
            select('cbo', grid, grid[0], 3, lambda x: self.fail('bad feature'), features=probes)

    def test_nsga_constraint_rank_and_crowding(self):
        h = {'a': reading(1, 40, 5), 'b': reading(2, 20, 5), 'c': reading(3, 10, 5),
             'd': reading(4, 40, 6), 'e': reading(.1, 1, 1, -.4),
             'f': reading(.2, 2, 1, -.2), 'g': dict(ok=False)}
        quality = _rank_and_crowding(list(h), h)
        self.assertEqual(pareto(h), ['a', 'b', 'c'])
        self.assertEqual(winner(h), 'a')
        self.assertEqual(quality['a'], (0, -math.inf))
        self.assertEqual(quality['b'], (0, -2.))
        self.assertEqual(quality['c'], (0, -math.inf))
        self.assertEqual([quality[x][0] for x in 'dfeg'], [1, 2, 3, 4])
        h.update(i=reading(1, 39, 5), j=reading(1, 39, 3))
        self.assertEqual(winner(h), 'j')
        self.assertEqual(pareto(h), ['b', 'c', 'j'])

    def test_nsga_holes_partial_generation_and_single_point(self):
        grid = space('ppo')[::5]
        h = select('nsga2', grid, grid[0], len(grid), lambda x: reading(), population=3)
        self.assertEqual(set(h), set(grid))
        self.assertEqual(set(pareto(h)), set(grid))
        only = select('nsga2', grid[:1], grid[0], 1, lambda x: reading())
        self.assertEqual(winner(only), grid[0])

    def test_sa_does_not_cross_feasibility_boundary(self):
        self.assertFalse(_accept(reading(), reading(.5, slack=-.01), 'sa', 1, 0.))
        self.assertTrue(_accept(reading(), reading(1.01), 'sa', 1, .1))
        self.assertFalse(_accept(reading(), reading(1.01), 'greedy', 1, .1))
