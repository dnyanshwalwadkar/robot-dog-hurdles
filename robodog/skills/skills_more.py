"""Part 3, skills 6 to 13. See skills.py for the shared base."""

import mujoco
import numpy as np

from robodog.core import courses, robot
from robodog.core import env as part1
from robodog.core.env import CTRL_DT
from robodog.core.robot import LANE_HALF
from robodog.jumping import jump
from robodog.skills.skills import NO_LEVELS, SKILLS, Skill, Steer


# ---- 6. One brain for everything
# ----------------------------------------------------------------------------
class OneBrain(Skill):
    """Walks over low things and jumps tall ones. Nobody tells it which is which: it has to look at
    the ground ahead."""

    kinds_ = (
        "medley",
        "hurdles",
        "boxes",
        "blocks",
        "walls",
        "stairs",
        "medley",
        "boxes",
        "walls",
        "hurdles",
    )
    WALK, LEAP, seconds = 0.8, 1.1, 22.0

    def setup(self):
        n = self.num_envs
        self.edge = np.full((n, 5), 1e9)
        self.top = np.zeros((n, 5))
        self.box = np.zeros((n, 5), bool)
        self.next = np.zeros(n, int)
        self.record = np.full(n, 0.33)

    def course(self, i):
        r, d, k = self.rng, self.level[i], self.kinds[i]
        if k != "medley":
            b, x = courses.make_course(k, d, r)
        else:
            b, x = [], r.uniform(1.2, 1.6)
            for part in r.permutation(["hurdles", "boxes", "stairs", "walls"]):
                if part == "hurdles":
                    a, x = courses.hurdles(r, d, x, 2)
                    x += 0.5
                elif part == "stairs":
                    a, x = courses.stairs(r, d, x, 3)
                    x += 0.6
                else:
                    L = r.uniform(1.3, 1.6) if part == "boxes" else r.uniform(0.06, 0.12)
                    a = [(x + L / 2, 0, L / 2, LANE_HALF, min(jump.height(part, d), 0.4), part)]
                    x += L + r.uniform(1.8, 2.2)
                b = b + a
            x -= 0.5
        tall = [q for q in b if q[5] in ("boxes", "walls")]
        self.edge[i], self.top[i], self.next[i], self.record[i] = 1e9, 0, 0, 0.33
        for n, q in enumerate(tall):
            self.edge[i, n], self.top[i, n], self.box[i, n] = q[0] - q[2], q[4], q[5] == "boxes"
        return b, x

    def score(self, p):
        edge, top, box = (
            self.edge[self.I, self.next],
            self.top[self.I, self.next],
            self.box[self.I, self.next],
        )
        ahead = edge - p.q[:, 0]
        zone = (ahead < 0.75) & (top > 0.17)
        near = ahead < 0.75
        fly = zone & ~p.contact.any(1) & ~p.shin.any(1)
        z = np.clip(p.q[:, 2], 0.33, top + 0.38)
        gain = np.where(zone, np.maximum(z - self.record, 0), 0)
        self.record = np.maximum(self.record, np.where(zone, z, 0))
        done = near & (ahead < -0.3) & (p.q[:, 2] > np.where(box, top + 0.15, 0.15))
        v = np.where((top > 0.17) & (ahead < 1.6), self.LEAP, self.WALK)
        sym = ((p.j[:, [1, 2, 7, 8]] - p.j[:, [4, 5, 10, 11]]) ** 2).sum(1)
        rate = 1.5 * np.clip(p.vx, -1, v) + 1.0 * np.exp(-((p.vx - v) ** 2) / 0.2) + self.in_lane(p)
        rate += np.where(
            zone, 1.5 * fly - 0.25 * np.minimum(sym, 4) - 0.5 * p.shin.sum(1), 0.9 * self.gait(p)
        ) + self.tidy(p, np.where(zone, 0.2, 0.8))
        self.next[done] += 1
        self.record[done] = 0.33
        return rate, 6 * gain + 2.0 * done, (p.up < 0.3) | p.belly


# ---- 7. Tricks
# ----------------------------------------------------------------------------------------------
class Tricks(Skill):
    """stand: up on the back legs. spin: turn on the spot, fast. dance: sway and bob to a beat, feet
    planted."""

    lane = False
    hz = 1.0
    seconds = 8.0
    kinds_ = ("stand", "spin", "dance", "stand")
    SPIN = 4.0  # rad/s

    def on_reset(self, i):
        self.x[i, {"stand": 4, "spin": 5, "dance": 6}[self.kinds[i]]] = 1

    def moves(self):
        a = 2 * np.pi * self.t * part1.GAIT_HZ
        return (
            0.30 * np.sin(a),
            0.18 * np.cos(a),
            0.25 + 0.045 * np.cos(2 * a),
        )  # roll, pitch, height

    def score(self, p):
        st, sp = self.K == "stand", self.K == "spin"
        lean = p.R[:, 2, 0]
        front = p.contact[:, :2].any(1)
        still = np.exp(-(p.v[:, 0] ** 2 + p.v[:, 1] ** 2) / 0.15)
        a = (
            2.5 * np.clip(lean, 0, 1)
            + 1.5 * np.clip((p.q[:, 2] - 0.25) / 0.2, 0, 1)
            + 1.0 * (~front & (lean > 0.5))
            + 0.7 * still * (lean > 0.5)
            - 0.05 * (p.v[:, 3:6] ** 2).sum(1).clip(0, 20)
            - 1.0 * p.R[:, 2, 1] ** 2
        )
        b = (
            3 * np.exp(-((p.v[:, 5] - self.SPIN) ** 2) / 3)
            + 0.3 * np.clip(p.v[:, 5], 0, self.SPIN)
            + still
            + 0.3 * np.exp(-(p.j**2).sum(1) / 3)
            - 1.5 * (1 - p.up)
        )
        roll, pitch, h = self.moves()
        c = (
            1.5 * np.exp(-((p.R[:, 2, 1] - np.sin(roll)) ** 2) / 0.015)
            + 1.5 * np.exp(-((p.R[:, 2, 0] + np.sin(pitch)) ** 2) / 0.015)
            + 1.5 * np.exp(-((p.q[:, 2] - h) ** 2) / 0.0006)
            + 0.8 * p.contact.mean(1)
            + 0.5 * still
            - 0.02 * p.v[:, 5] ** 2
        )
        rate = (
            np.where(st, a, np.where(sp, b, c))
            - 0.008 * p.dact
            - 4e-5 * (p.tau**2).sum(1)
            - 0.3 * p.shin.sum(1)
        )
        return rate, 0, p.belly | (~st & (p.up < 0.4)) | (st & (p.up < -0.5))


# ---- 8. Carrying a load
# -------------------------------------------------------------------------------------
def build_with_load(visual=False):
    """The robot plus a shallow tray on its back and a loose box in it."""
    orig = mujoco.MjSpec.compile

    def add(spec):
        B = mujoco.mjtGeom.mjGEOM_BOX
        t = spec.body("base").add_body(name="tray", pos=[-0.01, 0, 0.085])
        for size, pos in [
            ([0.15, 0.11, 0.006], [0, 0, 0]),
            ([0.15, 0.005, 0.014], [0, 0.11, 0.014]),
            ([0.15, 0.005, 0.014], [0, -0.11, 0.014]),
            ([0.005, 0.11, 0.014], [0.15, 0, 0.014]),
            ([0.005, 0.11, 0.014], [-0.15, 0, 0.014]),
        ]:
            t.add_geom(
                type=B,
                size=size,
                pos=pos,
                mass=0.05,
                contype=0,
                conaffinity=2,
                friction=[0.6, 0.01, 0.001],
                rgba=[0.15, 0.16, 0.19, 1],
            )
        q = spec.worldbody.add_body(name="load", pos=[0, 0, 0.45])
        q.add_freejoint()
        q.add_geom(
            name="load",
            type=B,
            size=[0.08, 0.065, 0.05],
            mass=1.0,
            contype=2,
            conaffinity=1,
            friction=[0.6, 0.01, 0.001],
            rgba=[0.93, 0.72, 0.2, 1],
        )
        for k in list(spec.keys):
            spec.delete(k)
        spec.option.iterations, spec.option.ls_iterations = (
            15,
            20,
        )  # a loose box needs a more careful solver
        return orig(spec)

    mujoco.MjSpec.compile = add
    try:
        return robot.build_model(visual)
    finally:
        mujoco.MjSpec.compile = orig


class Carry(Skill):
    """Take a loose 1 to 5 kg box across flat ground, blocks and low hurdles without dropping it. It
    is not told the weight."""

    build = staticmethod(build_with_load)
    kinds_ = ("flat", "blocks", "hurdles")
    SPEED = 0.6
    seconds = 24.0

    @property
    def qpos(self):
        return self.state[:, 1:20]

    @property
    def qvel(self):
        return self.state[:, 1 + self.nq : 1 + self.nq + 18]

    @property
    def load(self):
        return self.state[:, 20:27]

    def setup(self):
        m = self.models[0]
        self.lb = m.body("load").id
        self.unit = m.body_inertia[self.lb].copy()
        self.scratch = mujoco.MjData(m)

    def weigh(self, i, kg):
        m = self.models[i]
        m.body_mass[self.lb] = kg
        m.body_inertia[self.lb] = self.unit * kg
        mujoco.mj_setConst(
            m, self.scratch
        )  # MuJoCo precomputes values from the weight: refresh them

    def course(self, i):
        self.weigh(i, self.rng.uniform(1, 1 + 4 * self.level[i]))
        return courses.make_course(
            self.kinds[i], 0.6 * self.level[i], self.rng
        )  # obstacles up to 60% of Part 1's height

    def start(self, i, q, r, k):
        q[2] = 0.30
        self.load[i] = [q[0] - 0.01, q[1], q[2] + 0.145, *q[3:7]]

    def score(self, p):
        rel = np.einsum("nji,nj->ni", p.R, self.load[:, :3] - p.q[:, :3])
        lost = (rel[:, 2] < 0.10) | (np.abs(rel[:, 0] + 0.01) > 0.13) | (np.abs(rel[:, 1]) > 0.10)
        lv = self.state[:, 1 + self.nq + 18 : 1 + self.nq + 21] - p.v[:, :3]
        rate = (
            2 * np.exp(-((p.vx - self.SPEED) ** 2) / 0.08)
            + np.clip(p.vx, -1, self.SPEED)
            + self.in_lane(p)
            + self.gait(p)
            + self.tidy(p)
        )
        rate += (
            0.5 * np.exp(-((rel[:, 0] + 0.01) ** 2 + rel[:, 1] ** 2) / 0.003)
            - 0.3 * (lv**2).sum(1).clip(0, 4)
            - 2.0 * (p.R[:, 2, 1] ** 2 + 0.5 * p.R[:, 2, 0] ** 2)
        )
        return rate, -1.0 * lost, (p.up < 0.4) | p.belly | lost


# ---- 9. Crawling
# --------------------------------------------------------------------------------------------
class Crawl(Skill):
    """Duck under bars without touching them. Extra senses: distance to the next bar, its clearance,
    and where it ends."""

    kinds_ = ("bars",)
    SPEED = 0.5

    def clearance(self, d):
        return 0.38 - 0.14 * d  # 38 cm down to 24 cm; the robot stands about 33 cm tall

    def setup(self):
        n = self.num_envs
        self.a = np.full((n, 4), 1e9)
        self.b = np.full((n, 4), 1e9)
        self.c = np.full((n, 4), 1.0)
        self.next = np.zeros(n, int)

    def course(self, i):
        r, out, x = self.rng, [], self.rng.uniform(1.1, 1.5)
        self.a[i], self.b[i], self.c[i], self.next[i] = 1e9, 1e9, 1.0, 0
        for k in range(3):
            L, c = r.uniform(0.08, 0.7), self.clearance(self.level[i]) * r.uniform(1, 1.05)
            out.append((x + L / 2, 0, L / 2, LANE_HALF + 0.1, 0, "bar", 0, c))
            self.a[i, k], self.b[i, k], self.c[i, k] = x, x + L, c
            x += L + r.uniform(1.4, 1.9)
        return out, x - 0.6

    def _obs(self):
        a, b, c = (v[self.I, self.next] for v in (self.a, self.b, self.c))
        q = self.qpos[:, 0]
        self.x[:, 4] = np.clip(a - q, -0.8, 1.5)
        self.x[:, 5] = np.where(a - q < 1.5, (0.40 - c) * 8, 0)
        self.x[:, 6] = np.clip(b - q, -0.4, 1.5)
        return super()._obs()

    def score(self, p):
        a, b, c = (v[self.I, self.next] for v in (self.a, self.b, self.c))
        x = p.q[:, 0]
        under = x > a - 0.55
        past = x > b + 0.42
        self.next[past] += 1
        want = np.where(under, np.minimum(c - 0.10, 0.27), 0.27)
        rate = (
            2 * np.exp(-((p.vx - self.SPEED) ** 2) / 0.08)
            + 1.5 * np.clip(p.vx, -1, self.SPEED)
            + self.in_lane(p)
        )
        rate += (
            np.where(under, 0.5 * (p.contact != (p.ph < 0.5)).mean(1), self.gait(p))
            - np.where(under, 12, 4) * np.abs(p.q[:, 2] - want).clip(0, 0.2)
            - np.where(under, 2.0, 0) * p.R[:, 2, 0] ** 2
        )
        rate += self.tidy(p, np.where(under, 0.3, 0.8))
        return rate, 1.0 * past, (p.up < 0.4) | p.belly


# ---- 12. Getting ready for a real robot
# ---------------------------------------------------------------------
class Real(Steer):
    """Steering, but with the problems of real hardware: noisy senses, late commands, weak motors,
    unknown weight and grip.
    Each robot gets its own mix. level 0 is the clean simulator, 1 is the worst case."""

    fixed_severity = None  # None: random for every robot (training)

    def setup(self):
        n, m = self.num_envs, self.models[0]
        self.base = m.body("base").id
        self.scratch = mujoco.MjData(m)
        self.m0, self.i0, self.g0, self.b0, self.f0 = (
            m.body_mass[self.base],
            m.body_inertia[self.base].copy(),
            m.actuator_gainprm.copy(),
            m.actuator_biasprm.copy(),
            m.actuator_forcerange.copy(),
        )
        self.sev, self.delay = np.zeros(n), np.zeros(n, int)
        self.bias = np.zeros((n, 97))
        self.buf = np.zeros((3, n, 12))
        z = np.zeros(97)
        z[:3] = 0.20
        z[3:6] = 0.06
        z[6:9] = 0.03
        z[11:23] = 0.02
        z[23:35] = 0.06
        self.z = z  # size of the sensor noise

    def on_reset(self, i):
        super().on_reset(i)
        r, m = self.rng, self.models[i]
        s = self.sev[i] = r.uniform(0, 1) if self.fixed_severity is None else self.fixed_severity
        k = (self.m0 + s * r.uniform(-1, 4)) / self.m0
        m.body_mass[self.base] = self.m0 * k
        m.body_inertia[self.base] = self.i0 * k
        mujoco.mj_setConst(m, self.scratch)
        w = 1 - s * r.uniform(0, 0.3)
        m.actuator_gainprm[:] = self.g0 * w
        m.actuator_biasprm[:] = self.b0 * w
        m.actuator_forcerange[:] = self.f0 * w
        for g in self.foot_geoms:
            m.geom_friction[g, 0] = 0.8 * (1 - s * r.uniform(-0.4, 0.6))
        self.delay[i] = r.integers(0, 1 + round(2 * s))
        self.buf[:, i] = 0  # 0 to 40 ms late
        self.bias[i] = self.z * s * r.normal(size=97) * 0.7

    def _obs(self):
        o = super()._obs()
        s = self.sev[:, None]
        o[:, :97] += (self.bias + self.z * s * self.rng.normal(size=(self.num_envs, 97))).astype(
            np.float32
        )
        return o

    def step_async(self, a):
        a = np.clip(a, -5, 5).astype(float)
        self.buf = np.concatenate([a[None], self.buf[:2]])
        self._a = self.buf[self.delay, self.I]


# ---- 13. Backflip
# -------------------------------------------------------------------------------------------
class Backflip(Skill):
    """Crouch, jump, turn 360 degrees backwards, land. Practice starts in weak gravity, which rises
    to Earth's as it succeeds."""

    lane = False
    seconds = 2.6
    kinds_ = ("flip",)

    def gravity(self, d):
        return 5.0 + 4.81 * d

    def setup(self):
        n = self.num_envs
        self.turn = np.zeros(n)
        self.best = np.zeros(n)
        self.high = np.zeros(n)

    def on_reset(self, i):
        self.models[i].opt.gravity[2] = -self.gravity(self.level[i])
        self.turn[i] = self.best[i] = 0
        self.high[i] = 0.3
        self.clock0[i] = 0

    def _obs(self):
        t = self.steps * CTRL_DT
        self.x[:, 4] = 1
        self.x[:, 5] = t
        self.x[:, 6] = np.clip(self.turn, -1, 7) / 3
        self.x[:, 7] = np.sin(np.pi * t)
        return super()._obs()

    def score(self, p):
        t = self.steps * CTRL_DT
        self.turn -= p.v[:, 4] * CTRL_DT  # backwards is positive
        up_t, air_t, end_t = (t > 0.3) & (t < 0.75), (t > 0.4) & (t < 1.4), t > 1.0
        flying = ~p.contact.any(1)
        full = self.turn > 5.2
        new = np.clip(self.turn, 0, 2 * np.pi)
        gain = np.maximum(new - self.best, 0) * air_t
        self.best = np.maximum(self.best, new)
        z = np.clip(p.q[:, 2], 0.3, 0.75)
        rise = np.maximum(z - self.high, 0) * up_t
        self.high = np.maximum(self.high, z)
        rate = (
            np.where(
                t < 0.3, 1.0 * np.exp(-((p.q[:, 2] - 0.2) ** 2) / 0.003) + p.contact.mean(1), 0
            )
            + 1.0 * up_t * np.clip(p.v[:, 2], 0, 3.5)
            + 0.5 * air_t * flying
        )
        straight = np.exp(-(p.yaw**2) / 0.25)
        rate += (
            end_t
            * full
            * (0.3 + 0.7 * straight)
            * (
                2 * np.clip(p.up, 0, 1)
                + 2 * np.exp(-((p.q[:, 2] - 0.27) ** 2) / 0.01)
                + 1.5 * np.exp(-(p.j**2).sum(1) / 3)
                + p.contact.mean(1)
                + 1.0 * np.exp(-(p.v[:, :6] ** 2).sum(1) / 4)
            )
        )
        rate -= (
            2.0 * p.R[:, 2, 1] ** 2
            + 0.2 * (p.v[:, 3] ** 2 + p.v[:, 5] ** 2).clip(0, 40)
            + 0.3 * np.abs(p.v[:, 1])
            + 0.003 * p.dact
            + 2e-5 * (p.tau**2).sum(1)
            + 0.5 * np.clip(self.turn - 6.9, 0, 2)
            + 0.15 * np.minimum(((p.j[:, [1, 2, 7, 8]] - p.j[:, [4, 5, 10, 11]]) ** 2).sum(1), 6)
        )
        ok = (t > 2.2) & full & (p.up > 0.9) & (p.q[:, 2] > 0.18) & (p.contact.sum(1) >= 3)
        self.finish[ok] = -1e9
        return (
            rate,
            1.2 * gain + 6 * rise + (1 + 6.0 * straight) * ok,
            p.belly
            | p.shin.any(1) & (t > 1.0) & (p.up < 0)
            | (end_t & ~full & p.contact.any(1) & (t > 1.5))
            | (np.abs(p.R[:, 2, 1]) > 0.45),
        )  # tipping sideways ends the try: it kept twisting without this


SKILLS.update(
    {
        "onebrain": (OneBrain, "trained/jump.zip", 14, 0.4, 4e-4, 0.3, 0.3),
        "tricks": (Tricks, "trained/policy.zip", 9, 0.6, 5e-4, 1.0, 0),
        "carry": (Carry, "trained/policy.zip", 7, 0.35, 4e-4, 0.1, 0.4),
        "crawl": (Crawl, "trained/policy.zip", 7, 0.45, 4e-4, 0.0, 0.4),
        "real": (Real, "trained/skills/steer.zip", 10, 0.35, 4e-4, 1.0, 0),
        "backflip": (Backflip, "trained/jump.zip", 14, 0.6, 5e-4, 0.0, 0.8),
    }
)
NO_LEVELS |= {"tricks", "real"}
