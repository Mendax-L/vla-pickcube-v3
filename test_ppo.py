"""CPU-only checks for the optional synchronous PPO workload."""
import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ppo import PPO, act, gae, log_prob
from sac import draw, net
from train_ppo import parse, placement, run, ROUND_FIELDS


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class PPOTests(unittest.TestCase):
    def test_gae_stops_at_resets_and_bootstraps_timeout_and_last_step(self):
        reward = torch.tensor([[1., 10.], [6., 20.], [3., 30.]])
        old = torch.tensor([[1., 6.], [2., 7.], [3., 8.]])
        following = torch.tensor([[2., 7.], [400., 8.], [4., 9.]])
        term = torch.tensor([[False, False], [True, False], [False, False]])
        timeout = torch.tensor([[False, True], [False, False], [False, False]])
        adv, returns = gae(reward, old, following, term, timeout, gamma=.5, lam=.5)
        # t=1 env 0 ignores 400 and cuts off t=2. t=0 env 1 keeps 7/2
        # but none of the next episode. t=2 bootstraps both rollout edges.
        expected = torch.tensor([[2., 7.5], [4., 23.625], [2., 26.5]])
        torch.testing.assert_close(adv, expected)
        torch.testing.assert_close(returns, old+expected)
        with self.assertRaises(ValueError):
            gae(reward.flatten(), old, following, term, timeout)

    def test_behavior_stays_frozen_until_publish(self):
        torch.manual_seed(17)
        learner = PPO(6, 2, [torch.device('cpu')])
        state = torch.randn(8, 6)
        sampled, latent, logp, old_v = act(learner.old, state, torch.Generator().manual_seed(8))
        self.assertFalse(logp.requires_grad)
        self.assertLessEqual(float(sampled.abs().max()), 1.)
        params, _ = learner.old(state)
        torch.testing.assert_close(log_prob(params, latent), logp)
        self.assertTrue(torch.isfinite(log_prob(params, torch.full_like(latent, 80.))).all())
        before = {k: v.clone() for k, v in learner.old.state_dict().items()}
        metrics = learner.update((state, latent, logp, torch.ones(8), old_v+1))
        self.assertAlmostEqual(float(metrics[2]), 0., places=6)
        self.assertEqual(float(metrics[3]), 0.)
        for k, v in learner.old.state_dict().items():
            torch.testing.assert_close(v, before[k])
        learner.publish()
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in learner.old.state_dict().items()))
        for k, v in learner.old.state_dict().items():
            torch.testing.assert_close(v, learner.model.state_dict()[k])

    def test_cli_and_logical_placement(self):
        defaults = parse(['out'])
        self.assertEqual(defaults.steps // defaults.rollout_size, 16)
        self.assertEqual(defaults.steps // defaults.batch * defaults.epochs, 512)
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (['--rollout-size', '100'], ['--batch', '63'], ['--pipeline'],
                         ['--warmup', '128'], ['--utd', '1/4'], ['--limit', '16'], ['--sync', '8']):
                with self.assertRaises(SystemExit):
                    parse(['out', *args])
        with patch('torch.cuda.device_count', return_value=4):
            for layout in ('211', '121', '112'):
                args = parse(['out', '--mode', 'vla', '--checkpoint', 'fake',
                              '--layout', layout, '--gpu-order', '0312'])
                sim, infer, learn, _ = placement(args)
                self.assertEqual([len(sim), len(infer), len(learn)], list(map(int, layout)))
                self.assertEqual(sim+[d.index for d in infer+learn], [0, 3, 1, 2])
            args = parse(['out', '--mode', 'mani-zero', '--single'])
            sim, infer, learn, _ = placement(args)
            self.assertEqual(sim+[d.index for d in infer+learn], [0, 0, 0])

    def test_rollout_budget_barrier_and_actor_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = []
            for pipe in (False, True):
                out = root/str(pipe)
                args = parse([str(out), '--envs', '8', '--groups', '2', '--steps', '128',
                              '--epochs', '2', '--rollout-size', '64', '--batch', '16',
                              '--diagnose'] + (['--pipeline'] if pipe else []))
                with contextlib.redirect_stdout(io.StringIO()):
                    run(args)
                report = json.loads((out/'summary.json').read_text())
                reports.append(report)
                self.assertEqual((report['algorithm'], report['policy_regime']), ('ppo', 'on_policy'))
                self.assertEqual((report['rounds'], report['updates']), (2, 16))
                self.assertAlmostEqual(report['sim_wait_s'],
                                       report['rollout_step_s'] - report['rollout_overlap_s'])
                rounds = rows(out/'rounds.csv')
                self.assertEqual(list(rounds[0]), ROUND_FIELDS)
                self.assertEqual([int(r['behavior_version']) for r in rounds], [0, 1])
                self.assertEqual([int(r['published_version']) for r in rounds], [1, 2])
                self.assertEqual([int(r['total_updates']) for r in rounds], [8, 16])
                self.assertEqual([int(r['total_transitions']) for r in rounds], [64, 128])
                events = rows(out/'timeline.csv')
                for version in (0, 1):
                    def stage(name, v=version):
                        return [e for e in events if e['stage'] == name and int(e['version']) == v]
                    self.assertEqual(len(stage('act')), 8)
                    self.assertEqual(len(stage('step')), 16)
                    self.assertEqual(len(stage('infer')), 16)
                    self.assertEqual(len(stage('ppo_update')), 8)
                    gae_event, = stage('ppo_gae')
                    publication, = stage('ppo_sync', version+1)
                    self.assertLessEqual(float(stage('infer')[-1]['end_s']), float(gae_event['start_s']))
                    self.assertLessEqual(float(gae_event['end_s']), float(stage('ppo_update')[0]['start_s']))
                    self.assertLessEqual(float(stage('ppo_update')[-1]['end_s']), float(publication['start_s']))
                    if version == 0:
                        self.assertLessEqual(float(publication['end_s']), float(stage('act', 1)[0]['start_s']))
                self.assertEqual(json.loads((out/'memory.json').read_text())['process_devices'], [])
                self.assertEqual(sum(r['phase'] == 'ppo_minibatch_cpu' for r in rows(out/'costs.csv')), 16)
                actor = net(52, 4)
                actor.load_state_dict(torch.load(out/'actor.pt', map_location='cpu', weights_only=True))
                action, _ = draw(actor, torch.zeros(1, 52), deterministic=True)
                self.assertEqual(tuple(action.shape), (1, 2))
            for key in ('episodes', 'successes', 'mean_step_reward', 'updates'):
                self.assertEqual(reports[0][key], reports[1][key])


if __name__ == '__main__':
    unittest.main()
