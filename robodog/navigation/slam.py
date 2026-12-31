"""SLAM: draw a map of an unknown maze and find yourself on it, at the same time.

  python -m robodog.navigation.slam test
      map mazes it has never seen, then solve each again from memory
  python -m robodog.navigation.slam map out.png
      draw the map of one maze (add a number for another maze). Also saves the map: out.npz

Nothing here is learned. It is the classic method, and it gives orders to the trained steering
brain. The robot is never told its position. It gets
  odometry   its own speed, added up 50 times a second. Up to 6% off, so the position drifts
  a laser    240 distances up to 4 m, 5 times a second, with 1.5 cm of noise
docs/slam.js is the same method for the browser."""

import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from robodog.navigation.find_way import FindWay
from robodog.navigation.mazes import closed_maze

RAYS, RANGE, CELL, NX, NY, X0, Y0 = (
    240,
    4.0,
    0.05,
    300,
    320,
    -3.0,
    -8.0,
)  # map: 15 x 16 m in 5 cm squares, measured from where it first stood
P, TIGHT, ROOMY = (
    2 * CELL,
    0.28,
    0.5,
)  # planning squares; never plan closer to a wall than TIGHT; prefer ROOMY
ANG = 2 * np.pi * np.arange(RAYS) / RAYS - np.pi
BODY = np.array([-0.32, -0.16, 0, 0.16, 0.32])  # points along the robot, to keep clear of walls
MOVES = np.array(
    [
        (f, l, w)
        for f in (-0.25, 0, 0.25, 0.5, 0.8)
        for l in (-0.25, 0, 0.25)
        for w in (-1.1, -0.6, -0.25, 0, 0.25, 0.6, 1.1)
    ]
)
wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))


class Slam:
    def __init__(self, memory=None):
        """memory: the map from an earlier run (from save()), or nothing"""
        self.odds = (
            np.zeros((NX, NY)) if memory is None else memory["odds"].astype(float)
        )  # log-odds: above 0 = probably wall, below = probably free, 0 = never seen
        self.known = memory is not None
        self.complete = self.known and bool(memory["complete"])
        self.first = True
        self.pose, self.dead, self.speed = np.zeros(3), np.zeros(3), np.zeros(3)
        self.path, self.target, self.skip = (
            np.zeros((0, 2)),
            None,
            np.zeros((NX // 2, NY // 2), bool),
        )
        self.k = self.none = self.wait = 0

    def save(self):
        return dict(odds=self.odds.astype(np.float32), complete=self.complete)

    def odometry(self, v, dt):
        """1. Guess: add up the measured speed. "dead" does only this, to show how far off it ends
        up."""
        self.speed += 0.2 * (v - self.speed)
        for p in (self.pose, self.dead):
            c, s = np.cos(p[2]), np.sin(p[2])
            p += np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]) * dt
            p[2] = wrap(p[2])

    def scan(self, r):
        """2. Correct the guess with the laser. 3. Add this scan to the map."""
        hit = r < RANGE
        self.hits = np.stack([r * np.cos(ANG), r * np.sin(ANG)], -1)[hit]
        if not self.first or self.known:
            self.match(self.first)
        self.first = False
        x, y, t = self.pose
        end = np.minimum(r, RANGE)
        d = np.arange(0.1, RANGE, CELL)[None]
        a = (t + ANG)[:, None]
        k = d < end[:, None] - 0.06
        change = np.zeros((NX, NY))
        i, j, ok = self.at(x + d * np.cos(a), y + d * np.sin(a))
        k &= ok
        change[i[k], j[k]] = -0.4
        i, j, ok = self.at(x + end * np.cos(t + ANG), y + end * np.sin(t + ANG))
        k = hit & ok
        change[i[k], j[k]] = 0.9
        self.odds = np.clip(self.odds + change, -4, 5)

    def at(self, x, y):
        i, j = np.floor((x - X0) / CELL).astype(int), np.floor((y - Y0) / CELL).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < NX) & (j < NY)
        return np.clip(i, 0, NX - 1), np.clip(j, 0, NY - 1), ok

    def match(self, wide):
        """Move the guess until the laser hits land on walls that are already on the map."""
        if len(self.hits) < 20 or not (self.odds > 0.5).any():
            return
        d = distance_transform_edt(self.odds <= 0.5) * CELL
        F = np.where(d <= 0.15, np.exp(-(d**2) / (2 * 0.05**2)), 0)
        guess = self.pose.copy()
        h = self.hits

        def score(p):  # p: (n,3) positions to try
            c, s = np.cos(p[:, 2:]), np.sin(p[:, 2:])
            u = (p[:, :1] + c * h[:, 0] - s * h[:, 1] - X0) / CELL - 0.5
            v = (p[:, 1:2] + s * h[:, 0] + c * h[:, 1] - Y0) / CELL - 0.5
            i, j = (
                np.clip(np.floor(u).astype(int), 0, NX - 2),
                np.clip(np.floor(v).astype(int), 0, NY - 2),
            )
            f, g = np.clip(u - i, 0, 1), np.clip(v - j, 0, 1)
            m = (
                (1 - f) * ((1 - g) * F[i, j] + g * F[i, j + 1])
                + f * ((1 - g) * F[i + 1, j] + g * F[i + 1, j + 1])
            ).mean(1)
            return (
                m
                if wide
                else m
                - 0.5 * ((p[:, :2] - guess[:2]) ** 2).sum(1)
                - 0.5 * wrap(p[:, 2] - guess[2]) ** 2
            )

        best = guess
        if wide:  # a new run: first find itself on the old map
            G = (
                np.stack(
                    np.meshgrid(
                        np.arange(-0.4, 0.41, 0.08),
                        np.arange(-0.4, 0.41, 0.08),
                        np.arange(-0.6, 0.61, 0.05),
                        indexing="ij",
                    ),
                    -1,
                ).reshape(-1, 3)
                + guess
            )
            best = max(
                (b[np.argmax(score(b))] for b in np.array_split(G, 12)),
                key=lambda p: score(p[None])[0],
            )
        top, step, turn = score(best[None])[0], 0.04, 0.02
        for _ in range(60):
            if step < 0.002:
                break
            T = best + np.array(
                [
                    (step, 0, 0),
                    (-step, 0, 0),
                    (0, step, 0),
                    (0, -step, 0),
                    (0, 0, turn),
                    (0, 0, -turn),
                ]
            )
            s = score(T)
            k = np.argmax(s)
            if s[k] > top:
                top, best = s[k], T[k]
            else:
                step /= 2
                turn /= 2
        self.pose = np.array([best[0], best[1], wrap(best[2])])

    def survey(self):
        """4. Plan on its own map: where the walls are, how close each square is to one, and the
        cheapest way to everywhere it can reach."""
        O = self.odds.reshape(NX // 2, 2, NY // 2, 2)
        wall, free = (O > 0.5).any((1, 3)), (O < 0).any((1, 3))
        self.state = np.where(wall, 2, free * 1)  # 0 never seen, 1 free, 2 wall
        self.space = S = (
            distance_transform_edt(~wall) * P if wall.any() else np.full(wall.shape, 9.0)
        )
        me = self.cell(self.pose[:2])
        n = S.size
        ids = np.arange(n).reshape(S.shape)
        w = 1 + 25 * np.maximum(0, ROOMY - S) ** 1.5
        I, J, C = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, -1), (-1, 1)):
            a = tuple(slice(max(0, -e), m - max(0, e)) for e, m in zip((dx, dy), S.shape))
            b = tuple(slice(max(0, e), m - max(0, -e)) for e, m in zip((dx, dy), S.shape))
            k = (
                (self.state[b] == 1)
                & ((S[b] >= TIGHT) | (S[b] > S[a]))
                & ((self.state[a] == 1) | (ids[a] == ids[me]))
            )
            I.append(ids[a][k])
            J.append(ids[b][k])
            C.append(P * np.hypot(dx, dy) * w[b][k])
        g = coo_matrix(
            (np.concatenate(C), (np.concatenate(I), np.concatenate(J))), shape=(n, n)
        ).tocsr()
        cost, self.before = dijkstra(g, indices=ids[me], return_predecessors=True)
        self.cost = cost.reshape(S.shape)

    def cell(self, p):
        return tuple(
            np.clip(
                np.floor((np.asarray(p) - (X0, Y0)) / P).astype(int), 0, (NX // 2 - 1, NY // 2 - 1)
            )
        )

    def mid(self, q):
        return np.array([X0, Y0]) + (np.asarray(q) + 0.5) * P

    def clear(self, a, b, gap):
        """Is the straight line free of walls, with this much space on both sides?"""
        n = int(np.ceil(np.hypot(*(b - a)) / 0.05))
        q = np.floor(
            (a + (b - a) * np.arange(1, n + 1)[:, None] / max(n, 1) - (X0, Y0)) / P
        ).astype(int)
        return not (
            (self.state[q[:, 0], q[:, 1]] == 2) | (self.space[q[:, 0], q[:, 1]] < gap)
        ).any()

    def route(self, q):
        o, k = [], int(np.ravel_multi_index(q, self.cost.shape))
        while k >= 0:
            o.append(self.mid(np.unravel_index(k, self.cost.shape)))
            k = self.before[k]
        return np.array(o[::-1])

    def edge(self):
        """Where the map stops: free squares next to never-seen ones, in groups of 3 or more. -> the
        best square to look from, or None"""
        U = np.pad(self.state == 0, 1)
        E = (
            (self.state == 1)
            & (self.space > 0.15)
            & (U[2:, 1:-1] | U[:-2, 1:-1] | U[1:-1, 2:] | U[1:-1, :-2])
        )
        L, n = label(E, np.ones((3, 3)))
        best, to = 1e9, None
        for g in range(1, n + 1):
            G = np.argwhere(L == g)
            if len(G) < 3:
                continue
            lo, hi = np.maximum(G.min(0) - 5, 0), G.max(0) + 6
            M = np.argwhere(np.isfinite(self.cost[lo[0] : hi[0], lo[1] : hi[1]])) + lo
            i = tuple(M.T)
            if not len(M):
                continue
            d = np.hypot(*(M[:, None] - G[None]).transpose(2, 0, 1)) * P
            k = (d.min(1) <= 0.5) & (self.space[i] >= TIGHT) & ~self.skip[i]
            M, near = M[k], G[d[k].argmin(1)] if k.any() else []
            for m, q in sorted(zip(M, near), key=lambda x: self.cost[tuple(x[0])]):
                if self.clear(self.mid(m), self.mid(q), 0):
                    c = self.cost[tuple(m)] - (
                        self.target is not None and np.hypot(*(self.mid(m) - self.target)) < 0.5
                    )  # prefer the one it was already heading to
                    if c < best:
                        best, to = c, tuple(m)
                    break
        return to

    def decide(self, goal):
        """5. Where to go, 5 times a second. -> forward, sideways and turning speed for the steering
        brain"""
        if self.k % 2 == 0:
            self.survey()
            if not self.complete:
                if self.target is not None and np.hypot(*(self.target - self.pose[:2])) < 0.3:
                    self.wait += 1
                    if self.wait > 8:
                        i, j = np.indices(self.skip.shape)
                        q = self.cell(self.target)
                        self.skip |= np.hypot(i - q[0], j - q[1]) * P < 0.35
                        self.wait = 0  # stood there and saw nothing new: try elsewhere
                to = self.edge()
                if to is None:
                    self.none += 1
                    self.complete = self.none > 3
                else:
                    old, self.target = self.target, self.mid(to)
                    self.none = 0
                    self.path = self.route(to)
                    if old is None or np.hypot(*(old - self.target)) > 0.3:
                        self.wait = 0
            if self.complete:
                M = np.argwhere(np.isfinite(self.cost))
                q = M[np.argmin(np.hypot(*(self.mid(M) - goal).T) + 0.001 * self.cost[tuple(M.T)])]
                self.path = np.vstack([self.route(tuple(q)), goal])
        self.k += 1
        A, me = self.path, self.pose[:2]
        if not len(A):
            return np.array([0, 0, 0.5])
        i = start = int(np.argmin(np.hypot(*(A - me).T)))
        room = min(
            0.36, self.space[self.cell(me)] - 0.02
        )  # aim up to 60 cm ahead, but never cut a corner
        while (
            i < len(A) - 1
            and np.hypot(*(A[i + 1] - me)) < 0.6
            and (i < start + 2 or self.clear(me, A[i + 1], room))
        ):
            i += 1
        return self.move(*(A[i] - me))

    def move(self, dx, dy):
        """6. Imagine a second of each possible order. Keep nose, body and tail clear of what the
        laser sees, and take the best."""
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        gx, gy = c * dx + s * dy, c * dy - s * dx
        near = self.hits[(self.hits**2).sum(1) < 1.7]
        n = len(MOVES)
        v = np.tile(self.speed, (n, 1))
        p = np.zeros((n, 3))
        gap = np.full(n, 9.0)
        for k in range(1, 11):
            v += 0.35 * (MOVES * (1, 0.7, 1) - v)
            C, S = np.cos(p[:, 2]), np.sin(p[:, 2])
            p += 0.1 * np.stack([C * v[:, 0] - S * v[:, 1], S * v[:, 0] + C * v[:, 1], v[:, 2]], -1)
            if k % 2 == 0 and len(near):
                b = (
                    p[:, None, :2]
                    + BODY[:, None] * np.stack([np.cos(p[:, 2]), np.sin(p[:, 2])], -1)[:, None]
                )
                gap = np.minimum(gap, ((b[:, :, None] - near) ** 2).sum(-1).min((1, 2)))
        gap = np.sqrt(gap)
        left = np.hypot(gx - p[:, 0], gy - p[:, 1])
        turn = np.where(
            left < 0.15, 0, np.abs(wrap(np.arctan2(gy - p[:, 1], gx - p[:, 0]) - p[:, 2]))
        )
        return MOVES[
            np.argmin(
                2 * left
                + 0.5 * turn
                + 6 * np.maximum(0, 0.34 - gap)
                + 60 * np.maximum(0, 0.24 - gap)
                + 0.15 * (MOVES[:, 0] < 0)
                + 0.1 * np.abs(MOVES[:, 1])
            )
        ]


class World(FindWay):
    """One robot in a maze. This side knows the truth, and hands the map code only imperfect
    odometry and laser distances."""

    seconds = 300.0

    def course(self, i):
        self.B[i], self.goal[i] = closed_maze(self.rng, self.size)
        self.crumbs.clear(i)
        return [(b[0], b[1], b[2], b[3], 0.45, "pillar") for b in self.B[i] if b[0] > -50], 1e9

    def score(self, p):
        out = super().score(p)
        if not self.arrive:
            self.finish[:] = 1e9  # passing the target while still exploring doesn't count
        return out

    arrive = False

    def truth(self):
        p = self.qpos[0]
        w, x, y, z = p[3:7]
        return np.array([p[0], p[1], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])

    def measure(self):
        c, s = np.cos(self.truth()[2]), np.sin(self.truth()[2])
        v = self.qvel[0]
        return (
            np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[5]])
            * (1 + self.drift[0], 1 + self.drift[1], 1)
            + (0, 0, self.drift[2])
            + self.rng.normal(0, 0.05, 3)
        )

    def laser(self):
        x, y, t = self.truth()
        d = np.stack([np.cos(t + ANG), np.sin(t + ANG)], -1)[:, None] + 1e-9
        B = self.B[0]
        B = B[B[:, 0] > -50]
        a, b = (B[:, :2] - B[:, 2:] - (x, y)) / d, (B[:, :2] + B[:, 2:] - (x, y)) / d
        n, f = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        r = np.where((n > 0) & (f > n), n, RANGE).min(1)
        return np.where(r < RANGE, np.maximum(0.05, r + self.rng.normal(0, 0.015, RAYS)), RANGE)


def to_map(origin, p):
    c, s = np.cos(origin[2]), np.sin(origin[2])
    d = np.asarray(p)[:2] - origin[:2]
    return np.array([c * d[0] + s * d[1], c * d[1] - s * d[0]])


def run(legs, size, seed, memory=None):
    """One maze. memory: what an earlier run() on the same maze returned as its last value."""
    World.size = size
    e = World(1, level=1.0, seed=seed)
    o = e.reset()
    e.drift = e.rng.uniform([-0.06, -0.06, -0.01], [0.06, 0.06, 0.01])
    slam = Slam(memory and memory["map"])
    origin = memory["origin"] if memory else e.truth()
    goal = to_map(origin, e.goal[0])
    now = want = np.zeros(3)
    k = 0
    mapped = None
    worst = 0
    while True:
        slam.odometry(e.measure(), 0.02)
        if k % 10 == 0:
            slam.scan(e.laser())
            want = slam.decide(goal)
            here = to_map(origin, e.truth())
            worst = max(worst, np.hypot(*(slam.pose[:2] - here)))
            off = np.hypot(*(slam.dead[:2] - here))
            if slam.complete and mapped is None:
                mapped = k * 0.02
                e.arrive = True
        now = now + np.clip(want - now, (-0.05, -0.03, -0.1), (0.05, 0.03, 0.1))
        e.command(0, now)
        o = e._obs()
        o, _, d, _ = e.step(legs(o))
        k += 1
        if d[0]:
            s = e.stats[-1]
            return (
                dict(
                    ok=bool(s[2]),
                    fell=bool(s[3]),
                    seconds=k * 0.02,
                    mapped=mapped,
                    worst=worst,
                    odometry=off,
                ),
                slam,
                dict(map=slam.save(), origin=origin),
                goal,
            )


if __name__ == "__main__":
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    m = PPO.load("trained/skills/steer.zip", device="cpu")
    legs = lambda o: m.predict(o, deterministic=True)[0]
    if sys.argv[1] == "map":
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out = sys.argv[2]
        r, slam, memory, goal = run(legs, 5, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
        O = slam.odds
        k = np.argwhere(O > 0.5) * CELL + (X0, Y0)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(
            np.where(O > 0.5, 0, np.where(O < 0, 1, 0.8)).T,
            cmap="gray",
            vmin=0,
            vmax=1,
            origin="lower",
            extent=[X0, X0 + NX * CELL, Y0, Y0 + NY * CELL],
        )
        ax.plot(*slam.pose[:2], "o", color="#257de0", label="Where it thinks it is")
        ax.plot(*slam.dead[:2], "x", color="#d8472f", label="Counting steps alone")
        ax.plot(*goal, "*", color="#e0a800", ms=14, label="Target")
        ax.set_xlim(k[:, 0].min() - 0.3, k[:, 0].max() + 0.3)
        ax.set_ylim(k[:, 1].min() - 0.3, k[:, 1].max() + 0.3)
        ax.set_xlabel("metres")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.1), ncols=3, frameon=False)
        fig.savefig(out, dpi=120, bbox_inches="tight")
        np.savez_compressed(
            out.rsplit(".", 1)[0] + ".npz", origin=memory["origin"], **memory["map"]
        )
        print(r)
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        for size in (3, 5, 6):
            A, B = [], []
            for i in range(n):
                r, _, mem, _ = run(legs, size, 5000 + i)
                A.append(r)
                if r["ok"]:
                    B.append(run(legs, size, 5000 + i, mem)[0])
            g, h = [x for x in A if x["ok"]], [x for x in B if x["ok"]]
            mean = lambda L, k: np.mean([x[k] for x in L] or [np.nan])
            print(
                f"{size} x {size - 1} rooms: mapped and solved {len(g)}/{n} in {mean(g, 'seconds'):.0f} s, then {len(h)}/{len(g)} from memory in {mean(h, 'seconds'):.0f} s. Position never more than {100 * max(x['worst'] for x in A):.0f} cm off. Counting steps alone ends {100 * mean(A, 'odometry'):.0f} cm off",
                flush=True,
            )
