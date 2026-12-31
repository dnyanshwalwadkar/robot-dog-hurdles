"""Train one skill.   python -m robodog.skills.train_skill steer [--steps 9e6] [--out my_skills]"""

import argparse
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robodog.skills import skills


def new_policy(env, start, explore, lr, gamma=0.99):
    m = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        learning_rate=lr,
        n_steps=24,
        batch_size=1536,
        n_epochs=5,
        gamma=gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.002,
        vf_coef=0.5,
        max_grad_norm=1.0,
        target_kl=0.03,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
            activation_fn=torch.nn.ELU,
            log_std_init=float(np.log(explore)),
        ),
    )
    if start:  # copy an older brain; its new senses start with zero effect
        old = PPO.load(start, device="cpu").policy.state_dict()
        new = m.policy.state_dict()
        for k, v in old.items():
            if v.shape == new[k].shape:
                new[k] = v.clone()
            else:
                new[k].zero_()
                new[k][:, : v.shape[1]] = v
        new["log_std"].fill_(float(np.log(explore)))
        m.policy.load_state_dict(new)
    return m


class Log(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path, self.t0, self.k = path, time.time(), 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.k += 1
        if self.k % 80:
            return
        e = self.training_env
        e.stats = e.stats[-600:]
        b = self.model.ep_info_buffer
        kinds = sorted(set(e.kinds))
        L = np.array(e.level)
        K = np.array(e.kinds)
        print(
            f"{self.num_timesteps / 1e6:5.2f}M {time.time() - self.t0:5.0f}s rew {np.mean([x['r'] for x in b] or [0]):6.2f} len {np.mean([x['l'] for x in b] or [0]):4.0f} "
            f"std {self.model.policy.log_std.exp().mean().item():.2f} | "
            + " ".join(
                f"{k} L{L[K == k].mean():.2f} {100 * np.mean([s[2] for s in e.stats if s[0] == k] or [0]):.0f}%"
                for k in kinds
            ),
            flush=True,
        )
        self.model.save(self.path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("skill", choices=skills.SKILLS)
    p.add_argument("--steps", type=float)
    p.add_argument("--out", default="my_skills")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--start-from")
    p.add_argument("--explore", type=float)
    p.add_argument("--start-level", type=float)
    a = p.parse_args()
    cls, start, M, explore, lr0, lvl, replay = skills.SKILLS[a.skill]
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    env = cls(a.envs, level=1.0 if a.skill in skills.NO_LEVELS else None)
    if a.skill not in skills.NO_LEVELS:
        env.level[:] = lvl if a.start_level is None else a.start_level
        env.replay_min = replay
    m = new_policy(
        env,
        a.start_from or start,
        a.explore or explore,
        lambda left: 1e-4 + (lr0 - 1e-4) * left,
        getattr(cls, "gamma", 0.99),
    )
    path = os.path.join(a.out, a.skill)
    m.learn(int(a.steps or M * 1e6), callback=Log(path))
    m.save(path)
