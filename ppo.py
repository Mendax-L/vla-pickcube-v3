"""Synchronous on-policy reference for the scheduling study, independent of SAC replay."""
import math
from time import perf_counter as clock
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from backend import payload_bytes
from sac import net


GAMMA = .99
GAE_LAMBDA = .95
CLIP = .2
VALUE_WEIGHT = .5
LR = 3e-4
MAX_NORM = .5
SCALE = .25


class ActorCritic(nn.Module):
    def __init__(self, width, act):
        super().__init__()
        # The actor alone has the same state_dict and deterministic action as sac.draw.
        self.actor = net(width, 2*act)
        self.value = net(width, 1)

    def forward(self, state):
        return self.actor(state), self.value(state).squeeze(-1)


def log_prob(params, latent):
    """Density of the unit residual tanh(latent), before scaling and clamping.

    Keep the pre-tanh sample. The final clipped robot action is many-to-one, so
    reconstructing the policy sample from that action would give the wrong ratio.
    """
    mean, log_std = params.chunk(2, dim=-1)
    log_std = log_std.clamp(-5, 1)
    noise = (latent-mean)*(-log_std).exp()
    normal = -.5*(noise.square() + math.log(2*math.pi)) - log_std
    log_jacobian = 2*(math.log(2) - latent - F.softplus(-2*latent))
    return (normal-log_jacobian).sum(-1)


@torch.no_grad()
def act(old, state, rng):
    params, old_value = old(state)
    mean, log_std = params.chunk(2, dim=-1)
    latent = mean + log_std.clamp(-5, 1).exp()*torch.randn(mean.shape, generator=rng)
    base = state[:, -mean.shape[-1]:]
    action = (base + SCALE*latent.tanh()).clamp(-1, 1)
    return action, latent, log_prob(params, latent), old_value


class Step(NamedTuple):
    state: torch.Tensor
    latent: torch.Tensor
    old_logp: torch.Tensor
    old_v: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    next_state: torch.Tensor  # Before any reset, for time-limit bootstrapping.


@torch.no_grad()
def gae(reward, old_v, next_v, terminated, truncated, gamma=GAMMA, lam=GAE_LAMBDA):
    """All inputs are [time, env]. Only the time dimension is scanned."""
    if reward.ndim != 2 or any(x.shape != reward.shape for x in
                              (old_v, next_v, terminated, truncated)):
        raise ValueError('expected equal [time, env] arrays')
    delta = reward + gamma*next_v.masked_fill(terminated, 0.) - old_v
    # Termination disables bootstrap. A timeout keeps V(final observation).
    # Both cut the trace across reset. At a rollout edge use V(next) once.
    done = terminated | truncated
    adv = torch.empty_like(delta)
    carry = torch.zeros_like(delta[0])
    for i in reversed(range(len(delta))):
        carry = delta[i] + gamma*lam*carry.masked_fill(done[i], 0.)
        adv[i] = carry
    return adv, adv + old_v


@torch.no_grad()
def prepare(steps, old):
    """Use the same frozen value network for every target in this rollout."""
    batch = Step(*(torch.stack(xs) for xs in zip(*steps, strict=True)))
    next_v = old.value(batch.next_state).squeeze(-1)
    adv, returns = gae(batch.reward, batch.old_v, next_v, batch.terminated, batch.truncated)
    adv = (adv-adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    return tuple(x.flatten(0, 1) for x in
                 (batch.state, batch.latent, batch.old_logp, adv, returns))


class PPO:
    """One joint optimizer. Only publish() can replace the CPU behavior snapshot."""
    def __init__(self, width, action_dim, devices, costs=None):
        self.devices = devices
        self.device = devices[0]
        self.costs = costs
        self.model = ActorCritic(width, action_dim).to(self.device)
        self.parallel = (nn.DataParallel(self.model, device_ids=devices)
                         if len(devices) > 1 else self.model)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=LR)
        self.old = ActorCritic(width, action_dim).eval().requires_grad_(False)
        self.publish()

    def prepare_helper(self, helper):
        if len(self.devices) != 1 or self.device == helper or hasattr(self, '_dual'):
            raise RuntimeError('rolling requires one primary and one new learner helper')
        self._dual_devices = [self.device, helper]
        self._dual = nn.DataParallel(self.model, device_ids=self._dual_devices)

    def set_helper(self, active):
        # Both call paths point to the same master parameters and Adam state.
        self.parallel = self._dual if active else self.model
        self.devices = self._dual_devices if active else [self.device]

    @torch.no_grad()
    def publish(self):
        if self.costs:
            start = clock()
        snapshot = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        if self.costs:
            nbytes = payload_bytes(snapshot.values())
            self.costs.add('ppo_snapshot_d2h' if self.device.type == 'cuda' else 'ppo_snapshot_cpu',
                           start, 1, (self.device,), nbytes if self.device.type == 'cuda' else 0)
            start = clock()
        # load_state_dict copies into independent storage, including on the CPU toy path.
        self.old.load_state_dict(snapshot)
        if self.costs:
            self.costs.add('ppo_install_cpu', start, 1, payload=nbytes)

    def update(self, batch):
        if self.costs:
            start = clock()
        state, latent, old_logp, adv, returns = (x.to(self.device) for x in batch)
        if self.costs:
            cuda = self.device.type == 'cuda'
            self.costs.add('ppo_batch_h2d' if cuda else 'ppo_batch_cpu', start, len(state),
                           (self.device,), payload_bytes(batch) if cuda else 0)
            start = clock()
        params, value = self.parallel(state)
        log_ratio = log_prob(params, latent)-old_logp
        ratio = log_ratio.exp()
        clipped = ratio.clamp(1-CLIP, 1+CLIP)
        pi_loss = -torch.minimum(ratio*adv, clipped*adv).mean()
        value_loss = F.mse_loss(value, returns)
        self.opt.zero_grad(set_to_none=True)
        (pi_loss + VALUE_WEIGHT*value_loss).backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MAX_NORM, error_if_nonfinite=True)
        self.opt.step()
        if self.costs:
            self.costs.add('ppo_forward_backward_step', start, len(state), self.devices)
            start = clock()
        with torch.no_grad():
            kl = (ratio - 1 - log_ratio).mean()
            fraction = ((ratio-1).abs() > CLIP).float().mean()
            metrics = torch.stack((pi_loss, value_loss, kl, fraction)).cpu()
        if self.costs:
            self.costs.add('ppo_metrics_readback', start, len(state), (self.device,),
                           payload_bytes((metrics,)) if cuda else 0)
        if not torch.isfinite(metrics).all():
            raise FloatingPointError('non-finite PPO losses or ratios')
        return metrics
