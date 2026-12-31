"""Teach the robot to walk with PPO (reinforcement learning).

python -m robodog.walk.train --steps 20e6"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robodog.core.courses import KINDS
from robodog.core.env import DogEnv


class Log(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out = out
        self.t0 = time.time()
        self.k = 0
        self.f = open(os.path.join(out, "progress.csv"), "a", newline="")
        self.w = csv.writer(self.f)
        if self.f.tell() == 0:
            self.w.writerow(
                ["steps", "seconds", "reward", "length"]
                + [f"{a}_{k}" for k in KINDS for a in ("level", "done")]
            )

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.k += 1
        if self.k % 40:
            return
        e = self.training_env
        st = e.stats[-600:]
        e.stats = e.stats[-600:]
        ep = self.model.ep_info_buffer
        row = [
            self.num_timesteps,
            int(time.time() - self.t0),
            np.mean([x["r"] for x in ep] or [0]),
            np.mean([x["l"] for x in ep] or [0]),
        ]
        for k in KINDS:
            row += [
                np.mean([l for l, q in zip(e.level, e.kinds) if q == k]),
                np.mean([s[4] for s in st if s[0] == k] or [0]),
            ]
        self.w.writerow([round(float(x), 3) for x in row])
        self.f.flush()
        print(
            f"{row[0] / 1e6:6.2f}M {row[1]:5d}s rew {row[2]:6.2f} len {row[3]:4.0f} std {self.model.policy.log_std.exp().mean().item():.2f} | "
            + "  ".join(
                f"{k} L{row[4 + 2 * i]:.2f} {row[5 + 2 * i] * 100:3.0f}%"
                for i, k in enumerate(KINDS)
            ),
            flush=True,
        )
        self.model.save(os.path.join(self.out, "policy"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=float, default=20e6)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--out", default="trained")
    p.add_argument("--resume")
    p.add_argument("--start-level", type=float, default=0.05)
    p.add_argument("--replay-min", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=5e-4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    # hurdles, blocks and stairs get more robots than flat ground
    kinds = ["flat"] + ["hurdles", "blocks", "stairs"] * 3
    env = DogEnv(a.envs, kinds=kinds)
    env.level[:] = a.start_level
    env.replay_min = a.replay_min
    lr = lambda left: 1e-4 + (a.lr - 1e-4) * left
    if a.resume:
        model = PPO.load(
            a.resume, env=env, device="cpu", custom_objects={"learning_rate": lr, "lr_schedule": lr}
        )
    else:
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            learning_rate=lr,
            n_steps=24,
            batch_size=1536,
            n_epochs=5,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.002,
            vf_coef=0.5,
            max_grad_norm=1.0,
            target_kl=0.03,
            policy_kwargs=dict(
                net_arch=dict(pi=[256, 128], vf=[256, 128]),
                activation_fn=torch.nn.ELU,
                log_std_init=-0.3,
            ),
        )
        model.save(os.path.join(a.out, "untrained"))
    model.learn(int(a.steps), callback=Log(a.out))
    model.save(os.path.join(a.out, "policy"))
