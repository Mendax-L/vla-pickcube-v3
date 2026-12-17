"""Evaluate a frozen SmolVLA or residual policy in simulated Panda PickCube-v1.

The test is 100 *complete* episodes, not an arbitrary number of vector steps.
Use --validation during model selection. No demonstration data enters this run.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from backend import Frozen
from sac import draw, net

TASK = "Pick up the cube and move it to the goal."
MAX_STEPS = 50
FREQ = 20
SCALE = 0.25
VALIDATION = range(1_000_000, 1_000_020)
TEST = range(2_000_000, 2_000_100)


def wilson(wins, total):
    """Wilson score interval with a two-sided 95% normal critical value."""
    z = 1.959963984540054
    phat = wins / total
    center = (wins + z*z/2) / (total + z*z)
    half = z * math.sqrt(total*phat*(1-phat) + z*z/4) / (total + z*z)
    return [max(0., center-half), min(1., center+half)]


def observation(obs):
    q = obs["agent"]["qpos"].detach().cpu()
    rgb = obs["sensor_data"]["base_camera"]["rgb"].detach().cpu()
    if q.shape != (1, 9) or rgb.shape != (1, 128, 128, 3) or rgb.dtype != torch.uint8:
        raise ValueError("Expected Panda qpos [1,9] and base_camera uint8 RGB [1,128,128,3]")
    return q, rgb


@torch.no_grad()
def episode(env, base, actor, seed):
    # Re-seed the policy's flow noise too. Reset the scene once per episode.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    q, rgb = observation(obs)
    initial = hashlib.sha256(q.numpy().tobytes() + rgb.numpy().tobytes()).hexdigest()
    score = 0.
    for step in range(1, MAX_STEPS+1):
        image = rgb.permute(0, 3, 1, 2).float()/255
        action = base(q, image)
        if actor is not None:
            # Match train.py exactly. Only the residual is deterministic.
            feat = F.adaptive_avg_pool2d(image, (4, 4)).flatten(1)
            z, _ = draw(actor, torch.cat((q, feat, action), 1), deterministic=True)
            action = (action + SCALE*z).clamp(-1, 1)
        if action.shape != (1, 8) or not torch.isfinite(action).all():
            raise ValueError("Invalid action")
        obs, r, term, trunc, info = env.step(action.to(env.unwrapped.device))
        score += float(r.item())
        success = bool(info["success"].item())
        terminated = bool(term.item())
        truncated = bool(trunc.item())
        if success or terminated or truncated or step == MAX_STEPS:
            return dict(seed=seed, initial_sha256=initial, success=int(success), steps=step,
                        reward=score, terminated=int(terminated), truncated=int(truncated),
                        hit_horizon=int(step == MAX_STEPS))
        q, rgb = observation(obs)


def evaluate(env, base, actor, seeds, output):
    rows = []
    with (output/"episodes.csv").open("x", newline="") as f:
        for seed in seeds:
            row = episode(env, base, actor, seed)
            if not rows:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
    wins = sum(row["success"] for row in rows)
    return dict(episodes=len(rows), successes=wins, success_rate=wins/len(rows),
                wilson_95=wilson(wins, len(rows)), mean_steps=mean(row["steps"] for row in rows),
                mean_reward=mean(row["reward"] for row in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--validation", action="store_true")
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--base-only", action="store_true")
    choice.add_argument("--eval-actor", type=Path)
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error("Requires a GPU with ManiSkill 3, SAPIEN rendering and SmolVLA")
    import gymnasium as gym
    import mani_skill.envs

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    seeds = VALIDATION if args.validation else TEST
    actor = None
    if args.eval_actor:
        actor = net(9+48+8, 16)
        actor.load_state_dict(torch.load(args.eval_actor, map_location="cpu", weights_only=True))
        actor.eval()
    settings = dict(robot_uids="panda", num_envs=1, obs_mode="rgb",
                    control_mode="pd_joint_delta_pos", reward_mode="normalized_dense",
                    sim_backend="physx_cuda:0", render_backend="sapien_cuda:0",
                    sim_config=dict(control_freq=FREQ), max_episode_steps=MAX_STEPS)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(checkpoint=args.checkpoint, actor=str(args.eval_actor) if actor else None,
                  scale=SCALE, task=TASK, env="PickCube-v1", settings=settings,
                  split="validation" if args.validation else "test", seeds=list(seeds),
                  torch_version=str(torch.__version__), mani_skill_version=mani_skill.__version__)
    (args.out/"config.json").write_text(json.dumps(config, indent=2))
    env = gym.make(config["env"], **settings)
    try:
        if env.unwrapped.control_freq != FREQ or env.action_space.shape[-1] != 8:
            raise ValueError("Expected 20 Hz control and 8-dimensional actions")
        base = Frozen([torch.device("cuda:0")], args.checkpoint, TASK)
        try:
            result = evaluate(env, base, actor, seeds, args.out)
        finally:
            base.close()
    finally:
        env.close()
    (args.out/"summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
