"""Domain randomisation: every practice robot gets its own slightly wrong physics, so the brain
can't rely on one simulator's quirks.

  python -m robodog.realism.randomize walk --out my_robust [--steps 8e6]        also: jump
Then test it in the other simulator:   python -m robodog.realism.second_simulator --dir my_robust

It never trains in the second simulator. That one is only for testing."""

import argparse
import os

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

from robodog.core.env import CTRL_DT, DogEnv
from robodog.jumping.jump import JumpEnv
from robodog.pushes.train_push import Log


def randomized(cls):
    class Randomized(cls):
        """severity 0 is the normal simulator, 1 the full mix."""

        severity = 1.0
        push = 1.2

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            m = self.models[0]
            n = self.num_envs
            self.b = m.body("base").id
            self.feet = [m.geom(x).id for x in ("FL", "FR", "RL", "RR")]
            self.scratch = mujoco.MjData(m)
            self.wait = np.zeros(n, int)
            self.buf = np.zeros((2, n, 12))
            self.like = dict(
                mass=m.body_mass[self.b],
                inertia=m.body_inertia[self.b].copy(),
                gain=m.actuator_gainprm.copy(),
                bias=m.actuator_biasprm.copy(),
                force=m.actuator_forcerange.copy(),
                grip=m.geom_friction[self.feet[0], 0],
                com=m.body_ipos[self.b].copy(),
                loss=m.dof_frictionloss.copy(),
                damp=m.dof_damping.copy(),
                arm=m.dof_armature.copy(),
            )
            self.gentle = np.arange(n) % 4 == 0
            self.strength = np.full(n, self.push)
            self.ready = True  # gentle robots keep the normal physics, so nothing is forgotten

        def _reset_one(self, i):
            super()._reset_one(i)
            if getattr(self, "ready", False):
                self.shake(i)

        def shake(self, i):
            r, m, L = self.rng, self.models[i], self.like
            s = 0.0 if self.gentle[i] else self.severity
            u = lambda lo, hi: 1 + s * (r.uniform(lo, hi) - 1)
            k = 1 + s * r.uniform(-1, 2.5) / L["mass"]
            m.body_mass[self.b] = L["mass"] * k
            m.body_inertia[self.b] = L["inertia"] * k
            m.body_ipos[self.b] = L["com"] + s * r.uniform(-1, 1, 3) * (0.03, 0.015, 0.015)
            kp, kd, w = u(0.85, 1.15), u(0.75, 1.3), u(0.7, 1.05)
            m.actuator_gainprm[:, 0] = L["gain"][:, 0] * kp
            m.actuator_biasprm[:, 1] = L["bias"][:, 1] * kp
            m.actuator_biasprm[:, 2] = L["bias"][:, 2] * kd
            m.actuator_forcerange[:] = L["force"] * w
            m.dof_frictionloss[6:] = L["loss"][6:] * u(0.3, 1.8)
            m.dof_damping[6:] = L["damp"][6:] * u(0.3, 2.5)
            m.dof_armature[6:] = L["arm"][6:] * u(0.7, 1.3)
            m.geom_friction[self.feet, 0] = L["grip"] * u(0.6, 1.35)
            hard = s * r.random()
            m.opt.impratio = 1 + 14 * hard
            m.opt.cone = int(s > 0 and r.random() < 0.5)
            m.geom_solref[self.feet, 0] = 0.02 - 0.0125 * s * r.random()
            m.geom_solref[self.feet, 1] = 1.0
            m.geom_solimp[self.feet, 0] = 0.9 + 0.07 * hard
            mujoco.mj_setConst(m, self.scratch)  # soft to hard contacts
            self.wait[i] = r.random() < 0.6 * s
            self.buf[:, i] = 0

        def step_async(self, a):
            a = np.clip(a, -5, 5).astype(float)
            self.buf = np.stack([a, self.buf[0]])
            super().step_async(self.buf[self.wait, np.arange(self.num_envs)])  # 60% act 20 ms late

        def _shove(self):
            n = self.num_envs
            k = self.rng.random(n) < CTRL_DT / 3
            m = int(k.sum())
            if m:
                a = self.rng.uniform(-np.pi, np.pi, m)
                v = np.where(self.gentle[k], 0.5, self.push) * self.rng.uniform(0.2, 1, m)
                self.qvel[k, :2] += np.stack([np.cos(a), np.sin(a)], -1) * v[:, None]

    return Randomized


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("brain", choices=["walk", "jump"])
    p.add_argument("--steps", type=float, default=8e6)
    p.add_argument("--out", default="my_robust")
    p.add_argument("--start-from")
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    walk = a.brain == "walk"
    e = (
        randomized(DogEnv)(
            256, kinds=["flat", "hurdles", "hurdles", "stairs", "stairs", "blocks", "hurdles"]
        )
        if walk
        else randomized(JumpEnv)(256, kinds=["flat"] + ["boxes", "walls"] * 3, max_seconds=16)
    )
    e.level[:] = e.rng.uniform(0.2, 1, 256)
    e.replay_min = 0.25
    lr = lambda left: 8e-5 + (a.lr - 8e-5) * left
    m = PPO.load(
        a.start_from or ("trained/policy.zip" if walk else "trained/jump.zip"),
        env=e,
        device="cpu",
        custom_objects={"learning_rate": lr, "lr_schedule": lr},
    )
    m.policy.log_std.data.clamp_(min=float(np.log(0.3)))
    out = os.path.join(a.out, "policy" if walk else "jump")
    m.learn(int(a.steps), callback=Log(out))
    m.save(out, exclude=["lr_schedule"])
