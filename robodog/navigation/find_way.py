"""Skill 10: solve a maze. A small "navigator" brain looks around, remembers where it has been, and
gives orders to the steering brain.

  python -m robodog.navigation.find_way train
      about 40 minutes: practises on a simple dot-robot, no physics
  python -m robodog.navigation.find_way test
      runs the navigator on the real walking robot in full physics

The maze is closed all the way round, with one entrance and exactly one route to the target, so
there is no way to walk around it.
The robot isn't given a map. It sees 24 laser distances and its own "breadcrumbs": how often it has
already been in each direction.
"""

import sys
import time

import numpy as np
import torch
from gymnasium import spaces
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from robodog.core.robot import N_BOXES
from robodog.navigation.mazes import WALL, maze, pack
from robodog.skills.skills import Steer

RAYS, SEE, NOBS = 24, 3.0, 24 * 4 + 3 + 3 + 3
ANG = np.linspace(-np.pi, np.pi, RAYS, endpoint=False)
LO, HI = np.array([-0.2, -0.3, -1.1]), np.array([0.9, 0.3, 1.1])  # forward, sideways, turning
BODY, REACH = 0.30, 0.45  # safety radius, how close counts as arrived
X0, Y0, GRID, NX, NY = -1.5, -7.0, 0.2, 60, 70  # the memory: a grid of 20 cm squares


def field(r, n):
    """Pillars and short walls inside a fence. Only layouts with a way through at least 84 cm wide
    are used."""
    while True:
        goal = np.array([r.uniform(6, 8), r.uniform(-1.5, 1.5)])
        e = goal[0] + 1
        b = (
            [((0.7 + e) / 2, s * 2.9, (e - 0.7) / 2, WALL) for s in (-1, 1)]
            + [(e, 0, WALL, 2.9)]
            + [(0.7, s * 1.8, WALL, 1.1) for s in (-1, 1)]
        )
        while len(b) < n + 5:
            w = (
                r.uniform(0.12, 0.25),
                (r.uniform(0.5, 0.9) if r.random() < 0.35 else r.uniform(0.12, 0.25)),
            )
            c = np.array([r.uniform(1.5, goal[0] - 0.3), r.uniform(-2.6, 2.6)])
            if np.hypot(*(np.maximum(np.abs(goal - c) - w, 0))) >= 0.7:
                b.append((*c, *w))
        B = pack(b)
        if np.isfinite(route(B, goal, 0.42)[at(0.0, 0.0)]):
            return B, goal


def at(x, y):
    return np.clip(((np.asarray(x) - X0) / GRID).round().astype(int), 0, NX - 1), np.clip(
        ((np.asarray(y) - Y0) / GRID).round().astype(int), 0, NY - 1
    )


def route(B, goal, gap=0.33):
    """Walking distance to the target from every square, around the walls. Used for points while
    training. The robot never sees it."""
    x, y = np.meshgrid(X0 + GRID * np.arange(NX), Y0 + GRID * np.arange(NY), indexing="ij")
    near = clear(np.broadcast_to(B, (x.size, *B.shape)), x.ravel(), y.ravel()).reshape(NX, NY)
    free = near > gap
    cost = 1 + 2 * np.clip(0.5 - near, 0, 1)
    ids = np.arange(NX * NY).reshape(NX, NY)
    I, J, C = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a, b = (
            (slice(0, NX - dx), slice(max(0, -dy), NY - max(0, dy))),
            (slice(dx, NX), slice(max(0, dy), NY - max(0, -dy))),
        )
        k = free[a] & free[b]
        I.append(ids[a][k])
        J.append(ids[b][k])
        C.append((GRID * np.hypot(dx, dy) * (cost[a] + cost[b]) / 2)[k])
    g = coo_matrix(
        (np.concatenate(C), (np.concatenate(I), np.concatenate(J))), shape=(NX * NY,) * 2
    ).tocsr()
    return dijkstra(g, directed=False, indices=ids[at(*goal)]).reshape(NX, NY)


def look(B, x, y, yaw):
    """Distance to the nearest thing in 24 directions, like a simple laser scanner. B: (E,N,4)"""
    a = yaw[:, None] + ANG
    d = np.stack([np.cos(a), np.sin(a)], -1)[:, :, None]
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    o = np.stack([x, y], -1)[:, None, None]
    t1 = (B[:, None, :, :2] - B[:, None, :, 2:] - o) / d
    t2 = (B[:, None, :, :2] + B[:, None, :, 2:] - o) / d
    near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    return np.minimum(np.where((far > np.maximum(near, 0)), np.maximum(near, 0), SEE).min(-1), SEE)


class Crumbs:
    """The memory. Marks every square within 35 cm of the robot. Coming back after more than 4
    seconds counts as another visit."""

    AROUND = np.array(
        [(i, j) for i in range(-2, 3) for j in range(-2, 3) if np.hypot(i, j) * GRID <= 0.35]
    )

    def __init__(self, n):
        self.visits, self.seen, self.t = (
            np.zeros((n, NX, NY), np.float32),
            np.full((n, NX, NY), -1e3, np.float32),
            np.zeros(n),
        )

    def clear(self, i):
        self.visits[i] = 0
        self.seen[i] = -1e3
        self.t[i] = 0

    def drop(self, x, y, dt=0.2):
        self.t += dt
        i, j = at(x, y)
        i = np.clip(i[:, None] + self.AROUND[:, 0], 0, NX - 1)
        j = np.clip(j[:, None] + self.AROUND[:, 1], 0, NY - 1)
        e = np.arange(len(x))[:, None]
        self.visits[e, i, j] += self.t[:, None] - self.seen[e, i, j] > 4
        self.seen[e, i, j] = self.t[:, None]

    def feel(self, x, y, yaw, far):
        """What it remembers in each of the 24 directions: visits 0.6 m and 1.2 m away, and how
        recent the nearer one was."""
        a = yaw[:, None] + ANG
        e = np.arange(len(x))[:, None]
        out = []
        for d in (0.6, 1.2):
            k = np.clip(far - 0.15, 0, d)
            i, j = at(x[:, None] + k * np.cos(a), y[:, None] + k * np.sin(a))
            out.append(np.minimum(self.visits[e, i, j], 3) / 3)
            if d == 0.6:
                near = (i, j)
        return np.concatenate([*out, np.exp(-(self.t[:, None] - self.seen[(e, *near)]) / 6)], -1)


def senses(B, goal, x, y, yaw, vel, last, crumbs):
    g = goal - np.stack([x, y], -1)
    dist = np.hypot(*g.T)
    a = np.arctan2(g[:, 1], g[:, 0]) - yaw
    far = look(B, x, y, yaw)
    return np.concatenate(
        [
            far / SEE,
            crumbs.feel(x, y, yaw, far),
            np.stack([np.minimum(dist, 8) / 8, np.cos(a), np.sin(a)], -1),
            vel,
            last,
        ],
        -1,
    ).astype(np.float32)


def order(a):
    return LO + (np.clip(a, -1, 1) + 1) / 2 * (HI - LO)


def clear(B, x, y):
    return np.hypot(
        *np.moveaxis(
            np.maximum(np.abs(np.stack([x, y], -1)[:, None] - B[..., :2]) - B[..., 2:], 0), -1, 0
        )
    ).min(-1)


def worlds(n, seed):
    """Practice layouts, each with its table of walking distances: two thirds mazes, one third
    obstacle fields."""
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        B, goal = (
            field(r, r.integers(4, 18))
            if k % 3 == 0
            else maze(r, r.choice([2, 3, 4, 5, 6], p=[0.08, 0.17, 0.25, 0.25, 0.25]))
        )
        D = route(B, goal)
        bad = ~np.isfinite(D)
        far, near = distance_transform_edt(bad, return_indices=True)
        out.append((B, goal, np.minimum(D[tuple(near)] + far * GRID, 99).astype(np.float32), ~bad))
    return [np.stack(x) for x in zip(*out)]


class DotRobot(VecEnv):
    """A point that follows orders late and imprecisely, as the walking robot does. Thousands of
    times faster than physics."""

    def __init__(self, n=512, seed=0, layouts=5000):
        super().__init__(
            n, spaces.Box(-np.inf, np.inf, (NOBS,), np.float32), spaces.Box(-1, 1, (3,), np.float32)
        )
        self.r = np.random.default_rng(seed)
        self.W = worlds(layouts, seed)
        self.w = np.zeros(n, int)
        self.flip = np.ones(n)
        self.B, self.goal, self.crumbs = np.zeros((n, N_BOXES, 4)), np.zeros((n, 2)), Crumbs(n)
        self.p, self.v, self.a, self.k, self.ret, self.wins = (
            np.zeros((n, 3)),
            np.zeros((n, 3)),
            np.zeros((n, 3)),
            np.zeros(n, int),
            np.zeros(n),
            [],
        )
        self.gain, self.off = np.ones((n, 3)), np.zeros((n, 3))
        self.left = np.zeros(n)

    def one(self, i):
        r = self.r
        w = self.w[i] = r.integers(len(self.W[0]))
        f = self.flip[i] = r.choice([-1, 1])
        self.B[i], self.goal[i] = self.W[0][w], self.W[1][w]
        self.B[i, :, 1] *= f
        self.goal[i, 1] *= f
        self.p[i] = 0, r.uniform(-0.15, 0.15), r.uniform(-1, 1)
        if r.random() < 0.25:  # sometimes start somewhere inside
            X, Y = np.nonzero(self.W[3][w] & (self.W[2][w] < 40))
            k = r.integers(len(X))
            self.p[i] = X0 + GRID * X[k], f * (Y0 + GRID * Y[k]), r.uniform(-3.1, 3.1)
        self.v[i] = self.a[i] = 0
        self.k[i] = 0
        self.ret[i] = 0
        self.crumbs.clear(i)
        self.gain[i] = r.uniform([0.8, 0.5, 0.8], [1.1, 1.1, 1.1])
        self.off[i] = r.normal(0, [0.02, 0.03, 0.05])
        self.left[i] = self.walk(np.array([i]))[0]

    def walk(self, e):
        """Walking distance left, blended between the four nearest squares."""
        x, y = (
            np.clip((self.p[e, 0] - X0) / GRID, 0, NX - 1.01),
            np.clip((self.p[e, 1] * self.flip[e] - Y0) / GRID, 0, NY - 1.01),
        )
        i, j = x.astype(int), y.astype(int)
        u, v = x - i, y - j
        D, w = self.W[2], self.w[e]
        return (
            (1 - u) * (1 - v) * D[w, i, j]
            + u * (1 - v) * D[w, i + 1, j]
            + (1 - u) * v * D[w, i, j + 1]
            + u * v * D[w, i + 1, j + 1]
        )

    def obs(self):
        return senses(self.B, self.goal, *self.p.T, self.v, self.a, self.crumbs)

    def reset(self):
        [self.one(i) for i in range(self.num_envs)]
        return self.obs()

    def step_async(self, a):
        self.A = np.clip(a, -1, 1)

    def step_wait(self):
        da = ((self.A - self.a) ** 2).sum(1)
        self.a = self.A.copy()
        hit = np.zeros(self.num_envs, bool)
        want = order(self.A) * self.gain + self.off
        for _ in range(4):  # 5 decisions per second
            self.v += 0.2 * (want - self.v) + self.r.normal(size=self.v.shape) * 0.04
            c, s = np.cos(self.p[:, 2]), np.sin(self.p[:, 2])
            self.p += 0.05 * np.stack(
                [
                    c * self.v[:, 0] - s * self.v[:, 1],
                    s * self.v[:, 0] + c * self.v[:, 1],
                    self.v[:, 2],
                ],
                -1,
            )
            hit |= clear(self.B, *self.p[:, :2].T) < BODY
        self.crumbs.drop(*self.p[:, :2].T)
        left = self.walk(np.arange(self.num_envs))
        won = np.hypot(*(self.goal - self.p[:, :2]).T) < REACH
        self.k += 1
        late = self.k >= 450
        near = clear(self.B, *self.p[:, :2].T)
        rew = (
            1.0 * np.clip(self.left - left, -0.5, 0.5)
            - 0.02
            - 0.02 * da
            - 0.15 * np.clip(0.45 - near, 0, 1)
            - 3.0 * hit
            + 4.0 * won
        )
        self.left = left
        self.ret += rew
        done = hit | won | late
        o = self.obs()
        info = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            info[i] = {
                "terminal_observation": o[i].copy(),
                "TimeLimit.truncated": bool(late[i] and not hit[i] and not won[i]),
                "episode": {"r": self.ret[i], "l": int(self.k[i]), "t": 0},
            }
            self.wins.append((bool(won[i]), bool(hit[i])))
            self.one(i)
        return (self.obs() if done.any() else o), rew.astype(np.float32), done, info

    def close(self):
        pass

    def get_attr(self, n, indices=None):
        return [getattr(self, n, None)] * self.num_envs

    def set_attr(self, *a, **k):
        pass

    def env_method(self, *a, **k):
        pass

    def env_is_wrapped(self, *a, **k):
        return [False] * self.num_envs


class FindWay(Steer):
    """The real walking robot in a maze (kind "maze", size = rooms) or an obstacle field ("field",
    size = obstacles)."""

    auto = False
    seconds = 90.0
    kinds_ = ("arena",)
    kind, size = "maze", 5

    def setup(self):
        n = self.num_envs
        self.B, self.goal = np.zeros((n, N_BOXES, 4)), np.zeros((n, 2))
        self.last = np.zeros((n, 3))
        self.crumbs = Crumbs(n)

    def course(self, i):
        self.B[i], self.goal[i] = (maze if self.kind == "maze" else field)(self.rng, self.size)
        self.last[i] = 0
        self.crumbs.clear(i)
        return [(b[0], b[1], b[2], b[3], 0.45, "pillar") for b in self.B[i] if b[0] > -50], 1e9

    def on_reset(self, i):
        self.command(i, np.zeros(3))

    def _obs(self):
        keep, self.packed = self.packed, np.zeros_like(self.packed)
        self.packed[..., 0] = -100  # the steering brain only knows flat ground
        o = super()._obs()
        self.packed = keep
        return o

    def navigate(self, nav):
        """Call this 5 times a second."""
        p, v = self.qpos, self.qvel
        w, x, y, z = p[:, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = np.cos(yaw), np.sin(yaw)
        vel = np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 5]], -1)
        self.crumbs.drop(p[:, 0], p[:, 1])
        self.last = np.clip(
            nav.predict(
                senses(self.B, self.goal, p[:, 0], p[:, 1], yaw, vel, self.last, self.crumbs),
                deterministic=True,
            )[0],
            -1,
            1,
        )
        for i, o in enumerate(order(self.last)):
            self.command(i, o)

    def score(self, p):
        r, o, f = super().score(p)
        there = np.hypot(*(self.goal - p.q[:, :2]).T) < REACH
        self.finish[there] = -1e9
        return r, o, f


def solve(nav, legs, kind, size, n=100, seed=777):
    """-> percent that reached the target, percent that fell, average seconds"""
    e = FindWay(n, level=1.0, seed=seed)
    e.kind, e.size = kind, size
    o = e.reset()
    first, k = {}, 0
    while len(first) < n:
        if k % 10 == 0:
            e.navigate(nav)
            o = e._obs()
        o, _, d, _ = e.step(legs(o))
        k += 1
        for i, s in zip(np.flatnonzero(d), e.stats[-d.sum() :] if d.any() else []):
            first.setdefault(i, s)
    s = list(first.values())
    return (
        100 * np.mean([x[2] for x in s]),
        100 * np.mean([x[3] for x in s]),
        np.mean([x[5] for x in s if x[2]] or [0]) * 0.02,
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        torch.set_num_threads(2)
        torch.manual_seed(0)
        e = DotRobot()
        m = PPO(
            "MlpPolicy",
            e,
            device="cpu",
            n_steps=64,
            batch_size=4096,
            n_epochs=5,
            learning_rate=lambda l: 1e-4 + 5e-4 * l,
            gamma=0.99,
            ent_coef=0.003,
            target_kl=0.03,
            policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.ELU, log_std_init=-0.5),
        )
        t = time.time()
        out = sys.argv[2] if len(sys.argv) > 2 else "my_navigator"
        million = float(sys.argv[3]) if len(sys.argv) > 3 else 16

        def lr(_):
            return 1e-4 + 5e-4 * max(0, 1 - m.num_timesteps / million / 1e6)

        m.lr_schedule = lr
        while m.num_timesteps < million * 1e6:
            m.learn(500_000, reset_num_timesteps=False)
            m.lr_schedule = lr
            w = np.mean(e.wins[-2000:], 0) * 100
            print(
                f"{m.num_timesteps / 1e6:.1f}M {time.time() - t:.0f}s reached the target {w[0]:.0f}%, crashed {w[1]:.0f}%",
                flush=True,
            )
            m.save(out, exclude=["lr_schedule", "learning_rate"])
    else:
        nav = PPO.load(
            sys.argv[2] if len(sys.argv) > 2 else "trained/skills/navigator.zip", device="cpu"
        )
        legs = PPO.load(
            sys.argv[3] if len(sys.argv) > 3 else "trained/skills/steer.zip", device="cpu"
        )
        torch.set_num_threads(1)
        for kind, size in (("maze", 3), ("maze", 4), ("maze", 5), ("maze", 6), ("field", 16)):
            print(
                kind,
                size,
                "reached %.0f%%, fell %.0f%%, average %.0f s"
                % solve(nav, lambda o: legs.predict(o, deterministic=True)[0], kind, size),
                flush=True,
            )
