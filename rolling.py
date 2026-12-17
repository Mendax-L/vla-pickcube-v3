"""Switch one resident GPU between frozen inference and learner DataParallel.

Only the coordinator at a closed training boundary may call Rolling.finish.
The planner never reads scenario flags, delay settings or future timings.
Importing the controller and planner tests requires no ML dependencies.
"""
import csv
import json
import math
from pathlib import Path
from time import perf_counter as clock

A, B = '121', '112'
POLICIES = ('fixed_a', 'fixed_b', 'reactive', 'mpc_zero', 'mpc')
DEFAULTS = dict(window=512, horizon=3, reserve_mib=4096, switch_prior_s=.01,
                scenario='natural', delay_ms=0.)
FIELDS = ('window start_s end_s transitions updates version pending layout next_layout '
          'collect_s learn_s wait_s window_s estimate_a_s estimate_b_s horizon '
          'switch_pred_s switch_s decision_s min_free_mib reason phase delay_s').split()


def normalize(raw):
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS) - {'policy'}:
        raise ValueError('unknown rolling fields')
    cfg = {**DEFAULTS, **raw}
    if cfg.get('policy') not in POLICIES or cfg['scenario'] not in ('natural', 'shift'):
        raise ValueError('invalid policy or scenario')
    for k in ('window', 'horizon', 'reserve_mib', 'switch_prior_s', 'delay_ms'):
        v = cfg[k]
        if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
            raise ValueError('invalid rolling setting ' + k)
    if type(cfg['window']) is not int or cfg['window'] != 512:
        raise ValueError('the matched rolling window is 512 transitions')
    if type(cfg['horizon']) is not int or not 1 <= cfg['horizon'] <= 32:
        raise ValueError('horizon must be an integer in 1..32')
    if cfg['scenario'] == 'shift' and not 0 < cfg['delay_ms'] <= 10_000:
        raise ValueError('shift requires a positive delay_ms up to 10000')
    if cfg['scenario'] == 'natural':
        cfg['delay_ms'] = 0.
    return cfg


def read_config(args, algorithm):
    if args.rolling_config is None:
        return None
    cfg = normalize(json.loads(Path(args.rolling_config).read_text(encoding='utf-8')))
    if (args.mode != 'vla' or args.single or args.diagnose or args.layout != A
            or args.gpu_order != '0123' or args.envs != 16 or args.groups != 2
            or not args.pipeline or args.batch != 64 or args.steps % cfg['window']):
        raise ValueError('rolling requires VLA, 121/0123, E16, K2 pipeline, batch 64, '
                         'no diagnostics, whole windows')
    if algorithm == 'sac':
        if (args.algorithm != 'sac' or args.warmup != 1024 or args.utd != '1/4'
                or args.sync != 8 or args.limit != 16):
            raise ValueError('rolling SAC requires warmup 1024, UTD 1/4, publication 8, limit 16')
    elif algorithm != 'ppo' or args.rollout_size != 512 or args.epochs != 4:
        raise ValueError('rolling PPO requires 512 transitions and 4 epochs')
    return cfg


def phase_at(cfg, completed, total):
    if cfg['scenario'] == 'natural':
        return 'natural'
    return 'helper_delay' if total//3 <= completed < 2*total//3 else 'clear'


def first_action(layout, forecasts, penalties):
    """Exact two-state dynamic program. Pay only when the role changes.

    forecasts[h][x] is forecast service time in state x for future step h+1.
    On ties, stay. Only the first action is committed.
    """
    if not forecasts:
        return layout
    future = {A: 0., B: 0.}
    for costs in reversed(forecasts):
        value, actions = {}, {}
        for current, other in ((A, B), (B, A)):
            stay = costs[current] + future[current]
            move = penalties[current] + costs[other] + future[other]
            actions[current] = other if move < stay else current
            value[current] = min(stay, move)
        future = value
    return actions[layout]


class Planner:
    """Use only completed, post-warmup windows. Probe both roles online."""

    def __init__(self, cfg):
        self.policy = cfg['policy']
        self.lookahead = cfg['horizon']
        self.level, self.trend, self.last = {}, {}, {}
        self.penalty = {A: cfg['switch_prior_s'], B: cfg['switch_prior_s']}

    def observe_switch(self, origin, actual):
        self.penalty[origin] = .5*self.penalty[origin] + .5*actual

    def forecast(self, layout, h):
        if layout not in self.level:
            return None
        return self.level[layout] + self.trend[layout]*(1 - .5**h)

    def choose(self, current, index, remaining, window_s, collect_s, learn_s, updates):
        # Suppress the first cold PPO window and SAC's initial no-update windows.
        valid = index > 1 and updates > 0
        if valid:
            old = self.level.get(current, window_s)
            new = .4*old + .6*window_s
            self.level[current] = new
            self.trend[current] = max(-.2*new, min(.2*new, new-old))
            self.last[current] = index
        if not remaining:
            return current, 'end', 0
        if self.policy in ('fixed_a', 'fixed_b'):
            return current, 'fixed', 0
        if not valid:
            return current, 'warmup', 0
        if self.policy == 'reactive':
            return (A if collect_s >= learn_s else B), 'bottleneck', 1
        other = B if current == A else A
        if other not in self.level:
            return (other, 'calibrate', 0) if remaining > 1 else (current, 'hold', 0)
        if index-self.last[other] >= 5 and remaining > 1:
            return other, 'probe', 0
        horizon = min(self.lookahead, remaining)
        forecasts = [{x: self.forecast(x, h) for x in (A, B)} for h in range(1, horizon+1)]
        charged = self.penalty if self.policy == 'mpc' else {A: 0., B: 0.}
        return first_action(current, forecasts, charged), 'optimize', horizon


class Rolling:
    def __init__(self, args, base, learner, roles):
        import torch
        self.cuda = torch.cuda
        if self.cuda.device_count() != 4:
            raise RuntimeError('expose only the four assigned GPUs for rolling')
        self.cfg = args.rolling_config
        self.total = args.steps//self.cfg['window']
        self.ppo = getattr(args, 'rollout_size', None) == self.cfg['window']
        self.completed = self.last_updates = self.switches = 0
        self.switch_s = self.decision_s = self.delay_s = 0.
        self.planner = Planner(self.cfg)
        self.base, self.learner = base, learner
        helper = base.models[1][0]
        if helper.index != 2 or learner.device.index != 3:
            raise RuntimeError('expected logical GPU 2 as helper and 3 as learner primary')
        roles[helper] = 'rolling_helper'
        learner.prepare_helper(helper)
        self.layout = B if self.cfg['policy'] == 'fixed_b' else A
        self._activate(self.layout)
        self._guard()
        self.path = args.out/'decisions.csv'
        with self.path.open('x', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(FIELDS)

    def begin(self, start):
        self.start = self.begin_time = start

    def arm(self):
        # Called by the collector just before a vector step. The workload injector
        # is deliberately separate from the policy. No reset adds another delay.
        if self.layout == A and phase_at(self.cfg, self.completed, self.total) == 'helper_delay':
            self.base.helper_delay = self.cfg['delay_ms']/1000.

    def _guard(self):
        headroom = min(self.cuda.mem_get_info(d)[0] for d in range(4))//(1024**2)
        if headroom < self.cfg['reserve_mib']:
            raise RuntimeError(f'rolling free GPU memory below reserve ({headroom} MiB)')
        return headroom

    def _activate(self, target):
        # Simulation stays on logical GPU 0. All group jobs have returned.
        for d in (1, 2, 3):
            self.cuda.synchronize(d)
        self.base.set_helper(target == A)
        self.learner.set_helper(target == B)
        for d in (1, 2, 3):
            self.cuda.synchronize(d)

    def finish(self, *, cycle, version, updates, pending, collect_s, learn_s, wait_s, events):
        end = clock()
        current = self.layout
        index = self.completed + 1
        expected = 32*index if self.ppo else 128*max(0, index-2)
        published = index if self.ppo else expected//8
        if (pending != 0 or updates != expected or version != published or index > self.total
                or (cycle+1)*16 != index*self.cfg['window']):
            raise RuntimeError('incomplete rolling boundary')
        free = self._guard()
        count = updates-self.last_updates
        elapsed = end-self.begin_time
        target, reason, horizon = self.planner.choose(
            current, index, self.total-index, elapsed, collect_s, learn_s, count)
        switch_pred = self.planner.penalty[current] if self.cfg['policy'] == 'mpc' else 0.
        decided = clock()
        switch = 0.
        if target != current:
            self._activate(target)
            switched = clock()
            switch = switched-decided
            self.planner.observe_switch(current, switch)
            self.switches += 1
            self.layout = target
            events.append((cycle, -1, 'role_switch', decided, switched, 0, version, 0))
        events.append((cycle, -1, 'schedule_decision', end, decided, 0, version, 0))
        delay = self.base.helper_slept - self.delay_s
        phase = phase_at(self.cfg, self.completed, self.total)
        decision = decided-end
        row = (index, self.begin_time-self.start, end-self.start, self.cfg['window'], count,
               version, pending, current, target, collect_s, learn_s, wait_s, elapsed,
               self.planner.forecast(A, 1), self.planner.forecast(B, 1), horizon,
               switch_pred, switch, decision, free, reason, phase, delay)
        with self.path.open('a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(row)
        self.completed, self.last_updates = index, updates
        self.switch_s += switch
        self.decision_s += decision
        self.delay_s = self.base.helper_slept
        self.begin_time = clock()

    def summary(self):
        if self.completed != self.total:
            raise RuntimeError('incomplete rolling run')
        return dict(rolling_policy=self.cfg['policy'], scenario=self.cfg['scenario'],
                    windows=self.completed, window_size=self.cfg['window'],
                    switches=self.switches, switch_s=self.switch_s,
                    decision_s=self.decision_s, delay_s=self.delay_s)
