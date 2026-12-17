"""Optional synchronous residual PPO workload. For the SAC reference see train.py."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter as clock

import torch
from torch.nn import functional as F

from backend import Costs, Frozen, Groups, Mani, Toy
from ppo import (CLIP, GAMMA, GAE_LAMBDA, LR, MAX_NORM, SCALE, VALUE_WEIGHT,
                 PPO, Step, act, prepare)
from train import write_timeline
from rolling import Rolling, read_config


ROUND_FIELDS = (
    'round behavior_version published_version transitions total_transitions updates '
    'total_updates episodes successes reward_sum collect_s sim_wait_s gae_s update_s '
    'sync_s round_s pi_loss value_loss approx_kl clip_fraction'
).split()


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('out', type=Path)
    p.add_argument('--mode', choices=('toy', 'mani-zero', 'vla'), default='toy')
    p.add_argument('--checkpoint')
    p.add_argument('--task', default='Pick up the cube and move it to the goal.')
    p.add_argument('--layout', choices=('211', '121', '112', '111'), default='111')
    p.add_argument('--gpu-order', default='0123')
    p.add_argument('--single', action='store_true', help='co-locate layout 111 on cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--envs', type=int, default=8)
    p.add_argument('--groups', type=int, choices=(1, 2, 4), default=1)
    p.add_argument('--pipeline', action='store_true', help='overlap groups within a rollout only')
    p.add_argument('--steps', type=int, default=8192, help='total transitions across environments')
    p.add_argument('--rollout-size', type=int, default=512, help='global transitions per version')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--batch', type=int, default=64, help='global optimizer minibatch')
    p.add_argument('--image-transfer', choices=('fp32', 'uint8'), default='fp32')
    p.add_argument('--diagnose', action='store_true', help='adds GPU barriers, exclude from rankings')
    p.add_argument('--rolling-config', type=Path, help='layer 4 rolling policy JSON')
    a = p.parse_args(argv)
    if a.mode == 'vla' and not a.checkpoint:
        p.error('VLA requires a matching --checkpoint')
    if a.image_transfer == 'uint8' and a.mode != 'vla':
        p.error('uint8 applies only to VLA inference')
    if a.mode == 'toy' and (a.single or a.layout != '111'):
        p.error('toy uses CPU only')
    if a.single and a.layout != '111':
        p.error('--single requires layout 111')
    if sorted(a.gpu_order) != list('0123') or (a.layout == '111' and a.gpu_order != '0123'):
        p.error('nondefault GPU order requires a four-GPU layout and permutation of 0123')
    if min(a.envs, a.steps, a.epochs, a.batch, a.rollout_size) < 1 or a.rollout_size < 2:
        p.error('use positive counts and at least two transitions per rollout')
    if a.steps % a.rollout_size or a.rollout_size % a.envs or a.rollout_size % a.batch:
        p.error('steps must contain whole rollouts; envs and batch must divide rollout-size')
    if any(a.envs % (a.groups*int(n)) for n in a.layout[:2]) or a.batch % int(a.layout[2]):
        p.error('split each group and the global optimizer batch evenly across devices')
    if a.pipeline and a.groups == 1:
        p.error('--pipeline requires at least two groups')
    if a.rolling_config is not None:
        a.rolling_config = read_config(a, 'ppo')
    return a


def placement(a):
    sim, infer, learn = map(int, a.layout)
    if a.mode == 'toy':
        return [], [], [torch.device('cpu')], {}
    if torch.cuda.device_count() < (1 if a.single else sim+infer+learn):
        raise RuntimeError('not enough visible CUDA devices for this placement')
    ids = [0, 0, 0] if a.single else list(map(int, a.gpu_order[:sim+infer+learn]))
    devices = [torch.device('cuda', i) for i in ids]
    inference, learner = devices[sim:sim+infer], devices[sim+infer:]
    roles = {}
    for d in devices:
        names = []
        if d in inference and a.mode == 'vla':
            names.append('inference')
        if d in learner:
            names.append('learner')
        roles[d] = '+'.join(names) or 'parent_other'
    return ids[:sim], inference, learner, roles


class Collector:
    """Carries the simulator state, never a training sample, across versions."""
    def __init__(self, args, env, base, old, costs, events, rolling=None):
        self.a, self.env, self.base = args, env, base
        self.old, self.costs, self.events = old, costs, events
        self.rolling = rolling
        self.rng = torch.Generator().manual_seed(args.seed+7)
        self.state = None
        self.cycle = 0

    def encode(self, obs):
        q, pixels = obs
        if self.costs:
            start = clock()
        raw = pixels.permute(0, 3, 1, 2)
        image = raw.float()/255
        feat = F.adaptive_avg_pool2d(image, (4, 4)).flatten(1)
        if self.costs:
            self.costs.add('cpu_image_features', start, len(q))
        if self.base:
            action = self.base(q, raw if self.a.image_transfer == 'uint8' else image)
        elif self.a.mode == 'toy':
            action = (-q).clamp(-1, 1)
        else:
            action = torch.zeros(len(q), 8)
        return torch.cat((q, feat, action), 1)

    @torch.no_grad()
    def collect(self, version):
        if self.state is None:
            first = []
            for g, part in enumerate(self.env.envs):
                if self.costs:
                    self.costs.set_position(-1, g)
                start = clock()
                first.append(self.encode(part.obs()))
                self.events.append((-1, g, 'init', start, clock(), len(first[-1]), version, 0))
            self.state = torch.cat(first)
        steps = []
        episodes = wins = 0
        reward_sum = sim_wait = 0.
        for _ in range(self.a.rollout_size // self.a.envs):
            if self.rolling:
                self.rolling.arm()
            if self.costs:
                self.costs.set_position(self.cycle, -1)
            start = clock()
            action, latent, old_logp, old_v = act(self.old, self.state, self.rng)
            self.events.append((self.cycle, -1, 'act', start, clock(), len(action), version, 0))
            if self.costs:
                self.costs.add('cpu_residual', start, len(action))
            inference = []

            def record(g, stage, begin, end, n, done):
                nonlocal sim_wait
                self.events.append((self.cycle, g, stage, begin, end, n, version, done))
                if stage == 'step':
                    if self.costs:
                        self.costs.set_position(self.cycle, g)
                    # All inference spans that can overlap this step have already
                    # been recorded. This exposed duration is part of collect_s.
                    hidden = sum(max(0., min(end, e)-max(begin, b)) for b, e in inference)
                    sim_wait += max(0., end-begin-hidden)
                else:
                    inference.append((begin, end))

            r, ns, term, trunc, success, following = self.env.advance(action, self.encode, record)
            steps.append(Step(self.state, latent, old_logp, old_v, r, term, trunc, ns))
            done = term | trunc
            episodes += int(done.sum())
            wins += int((success & done).sum())
            reward_sum += r.sum().item()
            self.state = following
            self.cycle += 1
        return steps, episodes, wins, reward_sum, sim_wait


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    sim_ids, infer, devs, roles = placement(a)
    a.out.mkdir(parents=True, exist_ok=False)
    settings = dict(algorithm='ppo', policy_regime='on_policy', scale=SCALE, gamma=GAMMA,
                    gae_lambda=GAE_LAMBDA, clip=CLIP, value_weight=VALUE_WEIGHT, lr=LR,
                    max_grad_norm=MAX_NORM, entropy_weight=0.)
    config = {**vars(a), **settings}
    (a.out/'config.json').write_text(json.dumps(config, default=str, indent=2))
    costs = Costs() if a.diagnose else None
    cpu = a.mode == 'toy'
    learner = PPO(52 if cpu else 65, 2 if cpu else 8, devs, costs)
    rng = torch.Generator().manual_seed(a.seed+11)
    group_size = a.envs // a.groups

    def build(g):
        seed = a.seed + g*group_size
        return Toy(group_size, seed) if cpu else Mani(sim_ids, group_size, seed, costs, g)

    with ExitStack() as cleanup:
        base = Frozen(infer, a.checkpoint, a.task, costs) if a.mode == 'vla' else None
        if base:
            cleanup.callback(base.close)
        env = Groups(build, a.groups, a.pipeline)
        cleanup.callback(env.close)
        events = []
        rolling = Rolling(a, base, learner, roles) if getattr(a, 'rolling_config', None) else None
        collector = Collector(a, env, base, learner.old, costs, events, rolling)
        rounds = a.steps // a.rollout_size
        episodes = wins = updates = 0
        reward = 0.
        totals = dict(collect_s=0., sim_wait_s=0., gae_s=0., update_s=0., sync_s=0.)
        app_start = utc()
        start = clock()
        if rolling:
            rolling.begin(start)
        with (a.out/'rounds.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(ROUND_FIELDS)
            for version in range(rounds):
                begin = clock()
                steps, ends, ok, score, wait = collector.collect(version)
                collected = clock()
                cycle = collector.cycle-1
                if costs:
                    costs.set_position(cycle, -1)
                batch = prepare(steps, learner.old)
                del steps
                prepared = clock()
                events.append((cycle, -1, 'ppo_gae', collected, prepared, a.rollout_size, version, ends))
                if costs:
                    costs.add('ppo_gae', collected, a.rollout_size)
                metrics = []
                for _ in range(a.epochs):
                    # Shuffle only within this version. Every transition appears
                    # exactly once in each epoch, including the final minibatch.
                    for idx in torch.randperm(a.rollout_size, generator=rng).split(a.batch):
                        t0 = clock()
                        minibatch = tuple(x[idx] for x in batch)
                        if costs:
                            costs.add('ppo_minibatch_cpu', t0, len(idx))
                        metrics.append(learner.update(minibatch))
                        events.append((cycle, -1, 'ppo_update', t0, clock(), len(idx), version, 0))
                del batch, minibatch
                trained = clock()
                learner.publish()
                synced = clock()
                events.append((cycle, -1, 'ppo_sync', trained, synced, a.envs, version+1, 0))
                episodes += ends
                wins += ok
                reward += score
                updates += len(metrics)
                times = dict(collect_s=collected-begin, sim_wait_s=wait, gae_s=prepared-collected,
                             update_s=trained-prepared, sync_s=synced-trained)
                for name, t in times.items():
                    totals[name] += t
                writer.writerow([version+1, version, version+1, a.rollout_size, (version+1)*a.rollout_size,
                                 len(metrics), updates, ends, ok, score, *times.values(), synced-begin,
                                 *torch.stack(metrics).mean(0).tolist()])
                f.flush()
                if rolling:
                    # No further collection until the new version is visible.
                    rolling.finish(cycle=cycle, version=version+1, updates=updates, pending=0,
                                   collect_s=collected-begin, learn_s=synced-collected,
                                   wait_s=wait, events=events)
        end = clock()
        app_end = utc()
        if updates != a.steps // a.batch * a.epochs or collector.cycle*a.envs != a.steps:
            raise RuntimeError('incomplete PPO rollout or optimizer budget')
        (costs or Costs()).save(a.out, start, roles, env, a.diagnose)
        torch.save(learner.old.actor.state_dict(), a.out/'actor.pt')
        timing = write_timeline(a.out, events, start)
        report = dict(**settings, mode=a.mode, layout=a.layout, single=a.single,
                      groups=a.groups, envs=a.envs, pipeline=a.pipeline, seed=a.seed,
                      image_transfer=a.image_transfer, gpu_order=a.gpu_order, diagnose=a.diagnose,
                      evaluation=False, app_start_utc=app_start, app_end_utc=app_end,
                      transitions=a.steps, rollout_size=a.rollout_size, epochs=a.epochs,
                      batch=a.batch, rounds=rounds, updates=updates, seconds=end-start,
                      transitions_s=a.steps/(end-start), updates_s=updates/(end-start),
                      episodes=episodes, successes=wins, success_rate=wins/episodes if episodes else None,
                      mean_step_reward=reward/a.steps, **totals, **timing)
        if rolling:
            report.update(rolling.summary())
        (a.out/'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report))


if __name__ == '__main__':
    run(parse())
