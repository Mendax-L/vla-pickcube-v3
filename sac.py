"""Residual SAC. Critic and log probability both use the unit residual, before scaling."""
from copy import deepcopy
import math
from time import perf_counter as clock
import torch
from torch import nn
from torch.nn import functional as F


class Replay:
    """CPU ring. Only the learner thread reads/writes. Samples are drawn with replacement."""
    def __init__(self, capacity, seed):
        self.cap, self.total = capacity, 0
        self.rng = torch.Generator().manual_seed(seed)

    def add(self, *fields):
        if not self.total:
            self.buf = [torch.empty((self.cap, *x.shape[1:]), dtype=x.dtype) for x in fields]
        n = len(fields[0])
        assert n <= self.cap
        idx = (torch.arange(n)+self.total) % self.cap
        for b, x in zip(self.buf, fields, strict=True):
            b[idx] = x
        self.total += n

    def sample(self, batch):
        ids = torch.randint(min(self.total,self.cap), (batch,), generator=self.rng)
        return [b[ids] for b in self.buf]


def net(d, out):
    return nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,out))


def draw(actor, x, rng=None, deterministic=False):
    mu, log_std = actor(x).chunk(2,dim=-1)
    log_std = log_std.clamp(-5,1)
    if deterministic:
        return mu.tanh(), None
    eps = torch.randn(mu.shape, generator=rng, device=mu.device)
    z = mu + log_std.exp()*eps
    # Stable log |d tanh(z)/dz|.
    logp = -.5*(eps.square()+math.log(2*math.pi))-log_std-2*(math.log(2)-z-F.softplus(-2*z))
    return z.tanh(), logp.sum(-1,keepdim=True)


class Twins(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.q1,self.q2 = net(d,1), net(d,1)

    def forward(self,x,a):
        xa = torch.cat((x,a),-1)
        return torch.cat((self.q1(xa),self.q2(xa)),dim=-1)


class SAC:
    def __init__(self, d, act, devices, costs=None):
        self.devices=devices
        self.costs=costs
        self.device = devices[0]
        self.actor = net(d,2*act).to(self.device)
        self.critic = Twins(d+act).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        # DataParallel shards one global batch and reduces gradients onto the primary.
        def split(m):
            return nn.DataParallel(m,device_ids=devices) if len(devices)>1 else m
        self.pi,self.q,self.tq = map(split,(self.actor,self.critic,self.target))
        self.opt_pi = torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.opt_q = torch.optim.Adam(self.critic.parameters(),lr=3e-4)
        self.alpha, self.gamma, self.tau = .05,.99,.005

    def prepare_helper(self, helper):
        if len(self.devices) != 1 or self.device == helper or hasattr(self, '_dual'):
            raise RuntimeError('rolling requires one primary and one new learner helper')
        self._dual_devices = [self.device, helper]
        self._single = (self.actor, self.critic, self.target)
        self._dual = tuple(nn.DataParallel(m, device_ids=self._dual_devices) for m in self._single)

    def set_helper(self, active):
        # The actor, twin Q, target and optimizer states never change identity.
        self.pi, self.q, self.tq = self._dual if active else self._single
        self.devices = self._dual_devices if active else [self.device]

    def update(self, batch):
        s,a,r,ns,terminated,truncated,version = batch
        if self.costs:
            t0=clock()
        s,a,r,ns,terminated = (x.to(self.device) for x in (s,a,r,ns,terminated))
        if self.costs:
            amount=sum(x.numel()*x.element_size() for x in (s,a,r,ns,terminated))
            self.costs.add('sac_batch_h2d' if self.device.type=='cuda' else 'sac_batch_cpu',
                           t0,len(s),(self.device,),amount)
            t0=clock()
        with torch.no_grad():
            na,lp = draw(self.pi,ns)
            value = self.tq(ns,na).amin(-1,keepdim=True)-self.alpha*lp
            # Time limits bootstrap from the pre-reset observation.
            y = r+self.gamma*(~terminated).float()*value
        q = self.q(s,a)
        qloss = F.mse_loss(q,y.expand_as(q))
        self.opt_q.zero_grad(set_to_none=True)
        qloss.backward()
        self.opt_q.step()
        if self.costs:
            self.costs.add('sac_critic',t0,len(s),self.devices)
            t0=clock()
        self.critic.requires_grad_(False)
        new,lp = draw(self.pi,s)
        loss = (self.alpha*lp-self.q(s,new).amin(-1,keepdim=True)).mean()
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_pi.step()
        self.critic.requires_grad_(True)
        if self.costs:
            self.costs.add('sac_actor',t0,len(s),self.devices)
            t0=clock()
        with torch.no_grad():
            for dst,src in zip(self.target.parameters(),self.critic.parameters(),strict=True):
                dst.lerp_(src,self.tau)
        losses = torch.stack((loss.detach(),qloss.detach())).cpu()
        if self.costs:
            payload=losses.numel()*losses.element_size() if self.device.type=='cuda' else 0
            self.costs.add('sac_target_and_loss_readback',t0,len(s),(self.device,),payload)
        if not torch.isfinite(losses).all():
            raise FloatingPointError('non-finite SAC loss')
        return losses.tolist()
