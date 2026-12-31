"""Practice for the legs: walk, turn and stand level while a 2.5 kg weight wanders about on the
back, as an arm does.

  python -m robodog.arm.train_legs [out.zip] [steps]"""

import sys

import mujoco
import numpy as np

from robodog.skills.skills import SKILLS, Steer


class Laden(Steer):
    """Steering, with the weight of an arm in ever new positions. It feels the weight only through
    its own tilt and joints."""

    def setup(self):
        m = self.models[0]
        self.m0, self.i0, self.c0 = m.body_mass[1], m.body_inertia[1].copy(), m.body_ipos[1].copy()
        n = self.num_envs
        self.kg, self.at, self.to = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
        self.tmp = mujoco.MjData(m)

    def spot(self):
        r = self.rng
        return np.array([0.1 + r.uniform(-0.22, 0.34), r.uniform(-0.2, 0.2), r.uniform(0.05, 0.3)])

    def put(self, i):
        m, k, a = self.models[i], self.kg[i], self.at[i]
        M = self.m0 + k
        c = (self.m0 * self.c0 + k * a) / M
        e, f = self.c0 - c, a - c
        m.body_mass[1] = M
        m.body_ipos[1] = c
        m.body_inertia[1] = self.i0 + self.m0 * (e @ e - e * e) + k * (f @ f - f * f) + 0.02

    def on_reset(self, i):
        self.kg[i] = self.rng.uniform(1.6, 3.0)
        self.at[i] = self.to[i] = self.spot()
        self.put(i)
        mujoco.mj_setConst(self.models[i], self.tmp)
        super().on_reset(i)

    def score(self, p):
        for i in np.flatnonzero(self.rng.random(self.num_envs) < 0.012):
            self.to[i] = self.spot()
        for i in np.flatnonzero((self.steps % 3 == 0) & (np.abs(self.to - self.at).sum(1) > 0.01)):
            self.at[i] += np.clip(self.to[i] - self.at[i], -0.03, 0.03)
            self.put(i)
        r, once, fell = super().score(p)
        return (
            r
            + 1.5 * np.exp(-(p.R[:, 2, :2] ** 2).sum(1) / 0.02)
            + 0.8 * np.exp(-((p.q[:, 2] - 0.28) ** 2) / 0.001),
            once,
            fell,
        )


SKILLS["laden"] = (Laden, "trained/skills/steer.zip", 7, 0.35, 4e-4, 1.0, 0)
if __name__ == "__main__":
    import torch

    from robodog.skills.train_skill import Log, new_policy

    out = sys.argv[1] if len(sys.argv) > 1 else "my_laden.zip"
    torch.set_num_threads(2)
    torch.manual_seed(0)
    m = new_policy(Laden(256, level=1.0), SKILLS["laden"][1], 0.35, lambda f: 1e-4 + 3e-4 * f)
    m.learn(int(float(sys.argv[2])) if len(sys.argv) > 2 else 7_000_000, callback=Log(out))
    m.save(out, exclude=["lr_schedule", "learning_rate"])
