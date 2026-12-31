"""Part 2: teach the walking robot to jump.   python -m robodog.jumping.train_jump --steps 15e6"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robodog.jumping.jump import JUMP_KINDS, JumpEnv, height


class Log(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out, self.t0, self.k = out, time.time(), 0
        self.f = open(os.path.join(out, "jump_progress.csv"), "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(
            [
                "steps",
                "seconds",
                "reward",
                "boxes_height",
                "boxes_done",
                "walls_height",
                "walls_done",
            ]
        )

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.k += 1
        if self.k % 40:
            return
        e = self.training_env
        e.stats = e.stats[-600:]
        row = [
            self.num_timesteps,
            int(time.time() - self.t0),
            np.mean([x["r"] for x in self.model.ep_info_buffer] or [0]),
        ]
        for k in JUMP_KINDS:
            row += [
                np.mean([height(k, l) for l, q in zip(e.level, e.kinds) if q == k]),
                np.mean([s[2] for s in e.stats if s[0] == k] or [0]),
            ]
        self.w.writerow([round(float(x), 3) for x in row])
        self.f.flush()
        print(
            f"{row[0] / 1e6:6.2f}M {row[1]:5d}s rew {row[2]:6.2f} std {self.model.policy.log_std.exp().mean().item():.2f} | "
            f"boxes {row[3] * 100:3.0f} cm, finished {row[4] * 100:3.0f}%   walls {row[5] * 100:3.0f} cm, finished {row[6] * 100:3.0f}%",
            flush=True,
        )
        self.model.save(os.path.join(self.out, "jump"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=float, default=15e6)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--start-from", default="trained/policy.zip")
    p.add_argument("--out", default="my_jumper")
    p.add_argument("--start-level", type=float, default=0.0)
    p.add_argument("--replay-min", type=float, default=0.4)
    p.add_argument("--explore", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--walls", type=int, default=1, help="wall robots for every 2 box robots")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    env = JumpEnv(
        a.envs, kinds=["flat"] + (["boxes"] * 2 + ["walls"] * a.walls) * 3, max_seconds=16
    )
    # a negative start level spreads the robots over all heights from the beginning
    env.level[:] = a.start_level if a.start_level >= 0 else env.rng.uniform(0, 1, a.envs)
    env.replay_min = a.replay_min
    lr = lambda left: 1e-4 + (a.lr - 1e-4) * left
    model = PPO.load(
        a.start_from, env=env, device="cpu", custom_objects={"learning_rate": lr, "lr_schedule": lr}
    )
    if a.explore:
        model.policy.log_std.data.fill_(float(np.log(a.explore)))  # try bolder moves again
    model.learn(int(a.steps), callback=Log(a.out))
    model.save(os.path.join(a.out, "jump"))
