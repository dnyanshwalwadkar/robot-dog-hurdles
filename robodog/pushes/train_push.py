"""Make a trained brain hard to knock over.

  python -m robodog.pushes.train_push steer [--steps 6e6] [--out my_push]

It continues from the existing brain on its usual courses, with much stronger pushes, mostly from
the side.
Each robot has its own push strength: staying up makes the next pushes harder, falling makes them
easier.
Some robots only get gentle pushes, so that the brain doesn't forget its normal skill (--gentle .25
is one in four).
walk, jump, carry and steer needed a second, calmer round: see guides/4_PUSHES.md for the exact
commands."""

import argparse
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robodog.core.env import CTRL_DT, DogEnv
from robodog.jumping import jump
from robodog.pushes.push_test import path
from robodog.skills.skills import NO_LEVELS, SKILLS

GENTLE = 0.25
START, LOWEST, HARDEST, EVERY = 0.8, 0.5, 2.6, 2.2  # m/s, and seconds between pushes


def pushed(cls):
    class Pushed(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            n = self.num_envs
            self.strength = np.full(n, START)
            self.gentle = np.arange(n) % 20 < 20 * GENTLE
            self.strength[self.gentle] = LOWEST
            self.again = np.zeros(n, int)
            self.ready = True

        def _reset_one(self, i):
            if (
                getattr(self, "ready", False)
                and self.stats
                and self.steps[i] > 0
                and not self.gentle[i]
            ):
                self.strength[i] = np.clip(
                    self.strength[i] + (-0.1 if self.stats[-1][3] else 0.1), LOWEST, HARDEST
                )
            super()._reset_one(i)

        def _shove(self):
            n, r = self.num_envs, self.rng
            self.again -= 1
            k = (r.random(n) < CTRL_DT / EVERY) | (self.again == 0)
            m = int(k.sum())
            if not m:
                return
            self.again[k] = np.where(
                r.random(m) < 0.25, r.integers(10, 30, m), -1
            )  # sometimes a second push follows quickly
            q = self.qpos[k, 3:7]
            yaw = np.arctan2(
                2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
            )
            side = np.where(
                r.random(m) < 0.65,
                r.choice([-1, 1], m) * np.pi / 2 + r.normal(0, 0.3, m),
                r.uniform(-np.pi, np.pi, m),
            )
            v = self.strength[k] * r.uniform(0.4, 1, m)
            a = yaw + side
            dv = np.stack([np.cos(a), np.sin(a)], -1) * v[:, None]
            self.qvel[k, :2] += dv
            self.qvel[k, 3] += (
                -np.sin(side) * v * r.uniform(-0.3, 0.8, m)
            )  # a push above the middle also tips it
            if hasattr(self, "load"):
                i = 1 + self.nq + 18
                self.state[k, i : i + 2] += dv

        def _reward(self, s):
            r, fell, t = super()._reward(s)
            return r - 2.0 * fell, fell, t  # falling now costs three times as much

    return Pushed


class Log(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out, self.t0, self.k = out, time.time(), 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.k += 1
        if self.k % 80:
            return
        e = self.training_env
        e.stats = e.stats[-600:]
        b = self.model.ep_info_buffer
        h = ~e.gentle
        print(
            f"{self.num_timesteps / 1e6:5.2f}M {time.time() - self.t0:5.0f}s rew {np.mean([x['r'] for x in b] or [0]):6.2f} std {self.model.policy.log_std.exp().mean().item():.2f} | "
            f"push {e.strength[h].mean():.2f} m/s, fell {100 * np.mean([s[3] for s in e.stats] or [0]):.0f}%, level {np.mean(e.level):.2f}, finished {100 * np.mean([s[2] for s in e.stats] or [0]):.0f}%",
            flush=True,
        )
        self.model.save(self.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("brain")
    p.add_argument("--steps", type=float, default=6e6)
    p.add_argument("--out", default="my_push")
    p.add_argument("--start-from")
    p.add_argument("--explore", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--start-push", type=float, default=START)
    p.add_argument("--gentle", type=float, default=GENTLE)
    p.add_argument("--easiest", type=float, default=0.2, help="lowest course difficulty")
    p.add_argument("--kinds", help="courses to practise, e.g. flat,hurdles,hurdles")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    GENTLE = a.gentle
    k = a.kinds and a.kinds.split(",")
    if a.brain == "walk":
        e = pushed(DogEnv)(256, kinds=k or ["flat"] + ["hurdles", "blocks", "stairs"] * 3)
    elif a.brain == "jump":
        e = pushed(jump.JumpEnv)(256, kinds=k or ["flat"] + ["boxes", "walls"] * 3, max_seconds=16)
    else:
        e = pushed(SKILLS[a.brain][0])(256, level=1.0 if a.brain in NO_LEVELS else None, kinds=k)
    if a.brain not in NO_LEVELS:
        e.level[:] = e.rng.uniform(a.easiest, 1, 256)
        e.replay_min = a.easiest
    e.strength[~e.gentle] = a.start_push
    lr = lambda left: 8e-5 + (a.lr - 8e-5) * left
    m = PPO.load(
        a.start_from or path(a.brain),
        env=e,
        device="cpu",
        custom_objects={"learning_rate": lr, "lr_schedule": lr},
    )
    m.policy.log_std.data.clamp_(min=float(np.log(a.explore)))
    out = os.path.join(a.out, a.brain)
    m.learn(int(a.steps), callback=Log(out))
    m.save(out)
