"""Part 3: more skills for the same robot. Each class is one skill: its world, its senses and what
earns points.

Every skill sees the 97 numbers from Part 1 plus 8 extra ones (commands or skill-specific senses).
"""

import numpy as np
from gymnasium import spaces

from robodog.core import courses
from robodog.core import env as part1
from robodog.core.env import CTRL_DT, PHASE, DogEnv, make_obs, quat_rotmat
from robodog.core.robot import HOME, LANE_HALF, LEGS, N_BOXES

EXTRA = 8
COL = {
    "platform": (0.36, 0.42, 0.62, 1),
    "ramp": (0.80, 0.56, 0.25, 1),
    "ice": (0.62, 0.84, 0.95, 1),
    "bar": (0.85, 0.30, 0.28, 1),
    "pillar": (0.45, 0.47, 0.52, 1),
}
SWING = np.tile([4, 1, 0.5], 4)


# ---- boxes that can also slope: (x, y, half_length, half_width, height_at_centre, kind, slope,
# underside)
def height_at(packed, x, y):
    B = packed[:, None]
    inside = (np.abs(x[..., None] - B[..., 0]) <= B[..., 2]) & (
        np.abs(y[..., None] - B[..., 1]) <= B[..., 3]
    )
    h = B[..., 4]
    if packed.shape[-1] > 5:
        h = h + B[..., 5] * (x[..., None] - B[..., 0])
    return np.where(inside, h, 0).max(-1)


courses.height_at = height_at  # same answer as before for Part 1 and 2 courses


def place(model, first, boxes):
    """Put boxes into a compiled model and return what the robot's height sensor sees."""
    packed = np.zeros((N_BOXES, 6))
    packed[:, 0] = -100
    for i in range(N_BOXES):
        g = first + i
        quat = [1, 0, 0, 0]
        if i < len(boxes):
            x, y, hx, hy, h, kind, slope, under = (
                (tuple(boxes[i]) + (0, None))[:8] if len(boxes[i]) < 8 else boxes[i]
            )
            if under is not None:  # hangs in the air: not ground
                size, pos = np.array([hx, hy, 0.03]), (x, y, under + 0.03)
            elif slope:
                a = np.arctan(slope)
                c, s = np.cos(a), np.sin(a)
                size, pos = np.array([hx / c, hy, 0.05]), (x + s * 0.05, y, h - c * 0.05)
                quat = [np.cos(-a / 2), 0, np.sin(-a / 2), 0]
                packed[i] = x, y, hx, hy, h, slope
            else:
                size, pos = np.array([hx, hy, h / 2 + 0.05]), (x, y, h / 2 - 0.05)
                packed[i] = x, y, hx, hy, h, 0
            c = np.array(COL.get(kind) or courses.COLORS[kind])
            c[:3] *= 1 - 0.1 * (i % 2)
            model.geom_rgba[g] = c
        else:
            size, pos = np.array([0.1, 0.1, 0.1]), (0, 0, -5)
        model.geom_size[g], model.geom_pos[g], model.geom_quat[g] = size, pos, quat
        model.geom_sameframe[g] = 0
        model.geom_rbound[g] = np.linalg.norm(size)
        model.geom_aabb[g] = [0, 0, 0, *size]
    return packed


class P:
    pass


class Skill(DogEnv):
    lane = True  # may the robot see its heading and position across the lane?
    hz = 2.0  # rhythm clock, steps per second
    seconds = 14.0
    build = None  # a different robot model, if the skill needs one

    def __init__(self, n=256, level=None, seed=0, noise=True, kinds=None, **k):
        old = part1.build_model
        if self.build:
            part1.build_model = self.build
        try:
            super().__init__(
                n,
                kinds=kinds or self.kinds_,
                level=level,
                seed=seed,
                max_seconds=k.pop("max_seconds", self.seconds),
                noise=noise,
                **k,
            )
        finally:
            part1.build_model = old
        self.packed = np.zeros((n, N_BOXES, 6))
        self.x = np.zeros((n, EXTRA))
        self.observation_space = spaces.Box(-np.inf, np.inf, (part1.N_OBS + EXTRA,), np.float32)
        self.foot_geoms = [self.models[0].geom(l).id for l in LEGS]
        self.I = np.arange(n)
        self.K = np.array(self.kinds)
        self.setup()

    kinds_ = ("flat",)

    def setup(self):
        pass

    def course(self, i):
        return [], 1e9

    def on_reset(self, i):
        pass

    def start(self, i, q, r, k):
        pass

    @property
    def t(self):
        return self.clock0 + self.steps * CTRL_DT * self.hz / 2

    def _obs(self):
        o = make_obs(self.qpos, self.qvel, self.act, self.t, self.packed)
        if not self.lane:
            o[:, 9:11] = 0
        return np.concatenate([o, self.x], -1).astype(np.float32)

    def _reset_one(self, i):
        boxes, self.finish[i] = self.course(i)
        self.boxes_i = boxes
        self.packed[i] = place(self.models[i], self.first, boxes)
        k, r = float(self.noise), self.rng
        self.state[i] = 0
        yaw = r.uniform(-0.2, 0.2) * k
        q = self.qpos[i]
        q[:7] = [0, r.uniform(-0.15, 0.15) * k, 0.29, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        q[7:] = HOME + r.uniform(-0.1, 0.1, 12) * k
        self.act[i] = self.prev_act[i] = 0
        self.steps[i] = 0
        self.ret[i] = 0
        self.x[i] = 0
        self.clock0[i] = r.uniform(0, 0.5) * k
        self.start(i, q, r, k)
        self.on_reset(i)

    def parts(self, s):
        p = P()
        n = self.num_envs
        q, v = self.qpos, self.qvel
        p.q, p.v = q, v
        p.R = quat_rotmat(q[:, 3:7])
        p.up = p.R[:, 2, 2]
        p.yaw = np.arctan2(p.R[:, 1, 0], p.R[:, 0, 0])
        p.fpos, p.fvel = s[:, :12].reshape(n, 4, 3), s[:, 12:24].reshape(n, 4, 3)
        p.contact, p.shin, p.belly, p.tau = (
            s[:, 24:28] > 1,
            s[:, 28:32] > 1,
            s[:, 32] > 1,
            s[:, 33:45],
        )
        c, sn = np.cos(p.yaw), np.sin(p.yaw)
        p.vx, p.vy = c * v[:, 0] + sn * v[:, 1], -sn * v[:, 0] + c * v[:, 1]
        p.j = q[:, 7:] - HOME
        p.dact = ((self.act - self.prev_act) ** 2).sum(1)
        p.ph = (part1.GAIT_HZ * self.t[:, None] + PHASE) % 1
        p.bad = ~np.isfinite(q).all(1)
        return p

    def gait(self, p):
        """Trot to the rhythm clock and lift the feet."""
        swing = p.ph < 0.5
        g = np.maximum(
            height_at(self.packed, p.fpos[..., 0], p.fpos[..., 1]),
            height_at(self.packed, p.fpos[..., 0] + 0.08, p.fpos[..., 1]),
        )
        lift = np.clip(p.fpos[..., 2] - 0.022 - g, 0, 0.07) / 0.07
        return 0.6 * (p.contact != swing).mean(1) + 0.6 * (
            lift * swing * np.sin(2 * np.pi * p.ph).clip(0)
        ).sum(1)

    def tidy(self, p, scale=1.0):
        """Penalties shared by the walking skills."""
        return scale * (
            -0.6 * p.v[:, 2] ** 2
            - 0.05 * (p.v[:, 3:5] ** 2).sum(1)
            - 0.012 * p.dact
            - 2e-4 * (p.tau**2).sum(1)
            - 0.04 * (p.j**2 * SWING).sum(1)
            - 1.0 * p.R[:, 2, 1] ** 2
            - 0.4 * p.R[:, 2, 0] ** 2
            - 0.1 * ((p.fvel[..., :2] ** 2).sum(-1).clip(0, 4) * p.contact).sum(1)
        ) - 0.3 * p.shin.sum(1)

    def in_lane(self, p):
        return 0.5 * np.exp(-(p.q[:, 1] ** 2) / 0.1) + 0.5 * np.exp(-(p.yaw**2) / 0.1)

    def score(self, p):
        raise NotImplementedError  # -> (points per second, one-off points, failed)

    def _reward(self, s):
        p = self.parts(s)
        rate, once, fell = self.score(p)
        fell = fell | p.bad
        return np.nan_to_num(rate * CTRL_DT + once - 1.0 * fell), fell, {}


# ---- 1. Steering
# -------------------------------------------------------------------------------------------
class Steer(Skill):
    """Follow a command: forward speed, sideways speed, turning speed. Zero means stand still."""

    lane = False
    LIMITS = np.array([[-0.6, 1.0], [-0.4, 0.4], [-1.2, 1.2]])
    auto = True  # new random commands during training

    def command(self, i, c):
        self.x[i, :3] = c
        self.x[i, 3] = float(np.abs(c).sum() < 0.05)

    def draw(self, i):
        r = self.rng
        c = r.uniform(self.LIMITS[:, 0], self.LIMITS[:, 1])
        u = r.random()
        if u < 0.15:
            c[:] = 0
        elif u < 0.35:
            c[1:] = 0
        elif u < 0.5:
            c[:2] = 0
        self.command(i, c)

    def on_reset(self, i):
        self.draw(i)

    def score(self, p):
        if self.auto:
            for i in np.flatnonzero(self.rng.random(self.num_envs) < CTRL_DT / 3.5):
                self.draw(i)
        c, still = self.x[:, :3], self.x[:, 3] > 0.5
        rate = 2 * np.exp(-((p.vx - c[:, 0]) ** 2 + (p.vy - c[:, 1]) ** 2) / 0.08) + 1.2 * np.exp(
            -((p.v[:, 5] - c[:, 2]) ** 2) / 0.12
        )
        rate += np.where(
            still, 1.0 * p.contact.mean(1) - 0.3 * (p.j**2).sum(1), self.gait(p)
        ) + self.tidy(p)
        return rate, 0, (p.up < 0.4) | p.belly


# ---- 2. Gaps
# -----------------------------------------------------------------------------------------------
class Gaps(Skill):
    """Leap across gaps between platforms 0.6 m high. Missing one means falling in."""

    H, MIN, MAX, SPEED = 0.6, 0.10, 0.80, 1.4
    kinds_ = ("gaps",)

    def width(self, d):
        return self.MIN + (self.MAX - self.MIN) * d

    def setup(self):
        self.a = np.zeros((self.num_envs, 5))
        self.b = np.zeros((self.num_envs, 5))
        self.next = np.zeros(self.num_envs, int)

    def course(self, i):
        r, w = self.rng, self.width(self.level[i])
        out, x0, x1 = [], -1.2, r.uniform(1.4, 1.8)
        self.a[i], self.b[i] = 1e9, 1e9
        self.next[i] = 0
        for k in range(4):
            out.append(((x0 + x1) / 2, 0, (x1 - x0) / 2, LANE_HALF, self.H, "platform"))
            g = w * r.uniform(0.93, 1)
            self.a[i, k], self.b[i, k] = x1, x1 + g
            x0 = x1 + g
            x1 = x0 + r.uniform(1.6, 2.1)
        out.append(((x0 + x1) / 2 + 0.6, 0, (x1 - x0) / 2 + 0.6, LANE_HALF, self.H, "platform"))
        return out, x1

    def start(self, i, q, r, k):
        q[2] += self.H

    def score(self, p):
        a, b = self.a[self.I, self.next], self.b[self.I, self.next]
        zone = p.q[:, 0] > a - 0.5
        fly = zone & ~p.contact.any(1)
        done = (p.q[:, 0] > b + 0.3) & (p.q[:, 2] > self.H + 0.16)
        self.next[done] += 1
        rate = (
            1.5 * np.clip(p.vx, -1, self.SPEED)
            + np.exp(-((p.vx - self.SPEED) ** 2) / 0.3)
            + self.in_lane(p)
            + 1.0 * fly
        )
        rate += np.where(zone, 0, 0.5 * self.gait(p)) + self.tidy(p, np.where(zone, 0.15, 0.6))
        return rate, 2.0 * done, (p.up < 0.4) | p.belly | (p.q[:, 2] < self.H + 0.1)


# ---- 3. Slopes and ice
# --------------------------------------------------------------------------------------
class Slopes(Skill):
    """ramps: up to 28 degrees, up and down. ice: flat, but with almost no grip."""

    kinds_ = ("ramps", "ice")
    seconds = 24.0

    def angle(self, d):
        return 5 + 23 * d  # degrees

    def grip(self, d):
        return 0.8 * (0.12 / 0.8) ** d  # friction: 0.8 is rubber on floor, 0.12 is wet ice

    def course(self, i):
        r, d = self.rng, self.level[i]
        ice = self.kinds[i] == "ice"
        for g in self.foot_geoms:
            self.models[i].geom_friction[g, 0] = self.grip(d) if ice else 0.8
        if ice:
            return [(4.2, 0, 3.4, LANE_HALF, 0.004, "ice")], 7.0
        out, x, m = [], r.uniform(0.9, 1.2), np.tan(np.radians(self.angle(d) * r.uniform(0.9, 1)))
        for _ in range(2):
            L = r.uniform(1.1, 1.5)
            h = m * L
            out += [
                (x + L / 2, 0, L / 2, LANE_HALF, h / 2, "ramp", m, None),
                (x + L + 0.5, 0, 0.5, LANE_HALF, h, "ramp"),
                (x + 1.5 * L + 1, 0, L / 2, LANE_HALF, h / 2, "ramp", -m, None),
            ]
            x += 2 * L + 1.8
        return out, x

    def score(self, p):
        v = 0.6
        rate = (
            2 * np.exp(-((p.vx - v) ** 2) / 0.1)
            + np.clip(p.vx, -1, v)
            + self.in_lane(p)
            + self.gait(p)
            + self.tidy(p, 0.7)
        )
        return rate, 0, (p.up < 0.4) | p.belly


# ---- 4. Running
# ---------------------------------------------------------------------------------------------
class Run(Skill):
    """As fast as it can on flat ground."""

    hz = 3.0
    seconds = 10.0

    def score(self, p):
        qd = np.abs(p.v[:, 6:])
        rate = (
            1.2 * np.clip(p.vx, -1, 6) + self.in_lane(p) + 0.3 * (p.contact != (p.ph < 0.5)).mean(1)
        )
        rate += self.tidy(p, 0.12) - 0.04 * (np.clip(qd - 20, 0, None) ** 2).sum(
            1
        )  # keep joints under the 30 rad/s a real motor manages
        return rate, 0, (p.up < 0.4) | p.belly


# ---- 5. Getting up
# ------------------------------------------------------------------------------------------
class GetUp(Skill):
    """Dropped in any position, including upside down. Stand up and stay up. Practice starts
    slightly tilted and ends fully upside down."""

    lane = False
    seconds = 5.0
    REACH = np.tile([3.0, 1.5, 1.5], 4)  # bigger leg swings than walking needs

    def setup(self):
        n = self.num_envs
        self.was = np.zeros(n)
        self.steady = np.zeros(n)

    def step_async(self, a):
        self._a = np.clip(a, -5, 5).astype(float) * self.REACH

    def start(self, i, q, r, k):
        a = np.radians(40 + 140 * self.level[i]) * r.uniform(0.3, 1) * r.choice([-1, 1])
        way = r.normal(0, 0.5)  # mostly tipped to a side
        ax = np.array([np.cos(way), np.sin(way), 0])
        q[3:7] = [np.cos(a / 2), *np.sin(a / 2) * ax]
        q[2] = 0.34
        lo, hi = self.models[i].jnt_range[1:13].T
        q[7:] = r.uniform(np.maximum(lo, HOME - 0.9), np.minimum(hi, HOME + 0.9))
        self.was[i] = np.cos(a)
        self.steady[i] = 0

    def on_reset(self, i):
        self.x[i, 3] = 1

    def score(self, p):
        good = np.clip((p.up - 0.5) / 0.5, 0, 1)
        turned = p.up - self.was
        self.was = p.up.copy()
        rate = 1.5 * (p.up + 1) / 2 + good * (
            2 * np.exp(-((p.q[:, 2] - 0.27) ** 2) / 0.01)
            + 1.5 * np.exp(-(p.j**2).sum(1) / 2)
            + 0.5 * p.contact.mean(1)
        )
        rate -= (
            0.0008 * p.dact
            + 1e-5 * (p.tau**2).sum(1)
            + good * (0.0004 * (p.v[:, 6:] ** 2).sum(1) + 0.2 * (p.v[:, :6] ** 2).sum(1).clip(0, 8))
        )
        self.steady = np.where((p.up > 0.9) & (p.q[:, 2] > 0.2), self.steady + 1, 0)
        ok = (self.steps * CTRL_DT > 4.5) & (self.steady > 50)
        self.finish[ok] = -1e9
        return rate, 2.0 * turned + 2.0 * ok, np.zeros(self.num_envs, bool)


# name: (class, start from, million decisions, exploration, learning rate, start level, replay-from
# level)
SKILLS = {
    "steer": (Steer, "trained/policy.zip", 9, 0.45, 5e-4, 1.0, 0),
    "gaps": (Gaps, "trained/jump.zip", 9, 0.4, 4e-4, 0.0, 0.4),
    "slopes": (Slopes, "trained/policy.zip", 7, 0.4, 4e-4, 0.0, 0.4),
    "run": (Run, "trained/policy.zip", 9, 0.5, 4e-4, 1.0, 0),
    "getup": (GetUp, None, 9, 0.7, 6e-4, 0.0, 0.4),
}
NO_LEVELS = {"steer", "run"}  # skills without a difficulty ladder
