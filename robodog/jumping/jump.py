"""Part 2: jumping. Same robot, senses and motors as Part 1, but tall obstacles and new rewards.

boxes: platforms to jump ONTO and off again        walls: tall hurdles to jump OVER
"""

import numpy as np

from robodog.core import courses
from robodog.core.courses import LANE_HALF
from robodog.core.env import CTRL_DT, GAIT_HZ, PHASE, DogEnv, quat_rotmat
from robodog.core.robot import HOME

JUMP_KINDS = ["boxes", "walls"]
MIN_H, MAX_BOX, MAX_WALL = 0.10, 0.50, 0.40  # metres, at difficulty 0 and 1
RUN_SPEED = 1.1  # m/s: a jump needs a faster approach than Part 1's walk
courses.COLORS.update({"boxes": (0.55, 0.36, 0.66, 1), "walls": (0.85, 0.30, 0.28, 1)})
_part1_course = courses.make_course


def make_course(kind, d, rng):
    if kind not in JUMP_KINDS:
        return _part1_course(kind, d, rng)
    out, x = [], rng.uniform(1.5, 1.9)
    h = height(kind, d)
    for _ in range(3):
        hh = h * rng.uniform(0.93, 1.0)
        L = rng.uniform(1.3, 1.7) if kind == "boxes" else rng.uniform(0.06, 0.12)
        out.append((x + L / 2, 0, L / 2, LANE_HALF, hh, kind))
        x += L + rng.uniform(1.8, 2.3)
    return out, x - 0.8


def height(kind, d):
    return MIN_H + ((MAX_BOX if kind == "boxes" else MAX_WALL) - MIN_H) * d


courses.make_course = make_course  # env.py now understands the new courses too


class JumpEnv(DogEnv):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        n = self.num_envs
        self.next = np.zeros(n, int)
        self.record = np.full(n, 0.33)
        self.edge = np.full((n, 4), 1e9)
        self.top = np.zeros((n, 4))
        self.air = np.zeros(n)

    def _reset_one(self, i):
        super()._reset_one(i)
        if not hasattr(self, "next"):
            return
        self.next[i], self.record[i], self.air[i] = 0, 0.33, 0
        self.edge[i], self.top[i] = 1e9, 0
        if self.kinds[i] in JUMP_KINDS:
            b = self.packed[i, :3]
            self.edge[i, :3] = b[:, 0] - b[:, 2]
            self.top[i, :3] = b[:, 4]

    def _reward(self, s):
        n = self.num_envs
        I = np.arange(n)
        fvel = s[:, 12:24].reshape(n, 4, 3)
        foot, shin, belly, tau = s[:, 24:28], s[:, 28:32], s[:, 32], s[:, 33:45]
        q, v = self.qpos, self.qvel
        R = quat_rotmat(q[:, 3:7])
        up = R[:, 2, 2]
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        contact = foot > 1
        ph = (GAIT_HZ * self.t[:, None] + PHASE) % 1
        edge, top = self.edge[I, self.next], self.top[I, self.next]
        ahead = edge - q[:, 0]
        zone = ahead < 0.75  # close enough to take off
        walk = ~zone
        flying = zone & ~contact.any(1) & (shin < 1).all(1)
        # Each new best height near an obstacle earns points once, so bouncing on the spot is
        # worthless.
        z = np.clip(q[:, 2], 0.33, top + 0.38)
        gain = np.where(zone, np.maximum(z - self.record, 0), 0)
        self.record = np.maximum(self.record, np.where(zone, z, 0))
        cleared = (
            zone
            & (ahead < -0.30)
            & (q[:, 2] > np.where(np.array(self.kinds) == "boxes", top + 0.15, 0.15))
        )
        j = q[:, 7:] - HOME
        sym = ((j[:, [1, 2, 7, 8]] - j[:, [4, 5, 10, 11]]) ** 2).sum(1)
        t = {
            "run forward": 1.5 * np.clip(v[:, 0], -1, RUN_SPEED)
            + 1.0 * np.exp(-((v[:, 0] - RUN_SPEED) ** 2) / 0.25),
            "stay in lane": 0.5 * np.exp(-(q[:, 1] ** 2) / 0.1) + 0.5 * np.exp(-(yaw**2) / 0.1),
            "keep trot rhythm": 0.5 * walk * (contact == (ph >= 0.5)).mean(1),
            "both legs together": -0.25 * zone * np.minimum(sym, 4),
            "be airborne": 1.5 * flying,
            "don't bounce": -0.4 * walk * v[:, 2] ** 2,
            "don't wobble": -0.04 * v[:, 3] ** 2 - 0.02 * v[:, 4] ** 2 - 0.05 * v[:, 5] ** 2,
            "stay level": -1.0 * R[:, 2, 1] ** 2 - np.where(zone, 0.2, 0.5) * R[:, 2, 0] ** 2,
            "smooth actions": -np.where(zone, 0.004, 0.01)
            * ((self.act - self.prev_act) ** 2).sum(1),
            "save energy": -5e-5 * (tau**2).sum(1),
            "natural pose": -np.where(zone, 0.02, 0.04) * (j**2 * np.tile([4, 1, 0.5], 4)).sum(1),
            "no foot sliding": -0.08 * ((fvel[..., :2] ** 2).sum(-1).clip(0, 4) * contact).sum(1),
            "no shin bumps": -1.0 * (shin > 1).sum(1),
        }
        fell = (up < 0.3) | (belly > 1) | ~np.isfinite(q).all(1)
        r = sum(t.values()) * CTRL_DT + 6 * gain + 2.0 * cleared - 1.0 * fell
        self.next[cleared] += 1
        self.record[cleared] = 0.33
        self.air = np.where(flying, self.air + CTRL_DT, 0)
        return np.nan_to_num(r), fell, t
