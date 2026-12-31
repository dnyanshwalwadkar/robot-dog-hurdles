"""Follow one person through a house, and stay out of the way of everybody else.

  python -m robodog.vision.follow follow [n]
      follow the person in red while people in other colours walk about
  python -m robodog.vision.follow cross [n]
      reach a place while people cross its path, with and without predicting them

The person to follow is recognised by the camera: a person, in this colour. Everyone who moves is
noticed by the laser: something is standing where the map
says the floor is free. It keeps clear of where they are. Planning around where they will be is in
here too (predict), but it made things worse."""

import json
import sys

import numpy as np

from robodog.navigation import slam as S
from robodog.vision.detector import load
from robodog.vision.house import HouseMap, Resident, boxes, house
from robodog.vision.rooms import Rooms

R_PERSON = 0.22


class LivingMap(HouseMap):
    """A house map that knows some things move. They are tracked instead of drawn on the map."""

    # tried: planning around where people will be. It bumped into them more, see
    # guides/10_PEOPLE_AND_TEAMS.md
    predict = False

    def __init__(self, memory=None):
        super().__init__(memory)
        self.movers = []
        self.clock = 0.0

    def scan(self, r):
        self.clock += 0.2
        hit = r < S.RANGE
        self.hits = np.stack([r * np.cos(S.ANG), r * np.sin(S.ANG)], -1)[hit]
        if not self.first or self.known:
            self.match(self.first)
        self.first = False
        x, y, t = self.pose
        a = t + S.ANG
        ex, ey = x + r * np.cos(a), y + r * np.sin(a)
        i, j, ok = self.at(ex, ey)
        pad = [
            (np.clip(i + di, 0, S.NX - 1), np.clip(j + dj, 0, S.NY - 1))
            for di in (-2, 0, 2)
            for dj in (-2, 0, 2)
        ]
        free = np.max([self.odds[p] for p in pad], 0) < -0.7
        alive = hit & ok & free
        end = np.minimum(r, S.RANGE)
        d = np.arange(0.1, S.RANGE, S.CELL)[None]
        k = d < end[:, None] - 0.06
        change = np.zeros((S.NX, S.NY))
        i, j, ok = self.at(x + d * np.cos(a)[:, None], y + d * np.sin(a)[:, None])
        k &= ok
        change[i[k], j[k]] = -0.4
        k = hit & ~alive
        i, j, ok = self.at(ex[k], ey[k])
        change[i[ok], j[ok]] = 0.9
        self.odds = np.clip(self.odds + change, -4, 5)
        self.wall_hits = self.hits
        self.track(np.stack([ex, ey], -1), alive, np.array([x, y]))

    def track(self, P, alive, me):
        """Group neighbouring laser points into people, and match them with the ones it already
        knew."""
        seen = []
        run = []
        for k in np.r_[np.flatnonzero(alive), 10**6]:
            if run and (k - run[-1] > 3 or np.hypot(*(P[k] - P[run[-1]])) > 0.3):
                if len(run) >= 2:
                    c = P[run].mean(0)
                    u = c - me
                    seen.append(c + u / max(np.hypot(*u), 0.1) * R_PERSON * 0.6)
                run = []
            if k < 10**6:
                run.append(k)
        for m in self.movers:
            m["at"] = m["at"] + 0.2 * m["v"]
            m["lost"] += 1
        for c in seen:
            f = [
                m for m in self.movers if np.hypot(*(m["at"] - c)) < 0.45 + 0.2 * np.hypot(*m["v"])
            ]
            if f:
                m = min(f, key=lambda m: np.hypot(*(m["at"] - c)))
                e = c - m["at"]
                m["at"] = m["at"] + 0.6 * e
                m["v"] = np.clip(m["v"] + 0.3 * e / 0.2, -1.6, 1.6)
                m["n"] += 1
                m["lost"] = 0
            else:
                self.movers.append(dict(at=c, v=np.zeros(2), n=1, lost=0))
        self.movers = [m for m in self.movers if m["lost"] < 4]

    def camera(self, floor_pts, low_pts, **k):
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        M = np.array([[c, s], [-s, c]])
        for m in self.movers:
            if len(low_pts):
                low_pts = low_pts[np.hypot(*(low_pts @ M + self.pose[:2] - m["at"]).T) > 0.5]
        super().camera(floor_pts, low_pts, **k)

    def move(self, dx, dy):
        """Like slam.move, but people are where they will be at each moment of the imagined second
        and a half."""
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        gx, gy = c * dx + s * dy, c * dy - s * dx
        rot = np.array([[c, -s], [s, c]])
        old = self.wall_hits
        people = [m for m in self.movers if m["n"] >= 2]
        Q = np.array([(m["at"] - self.pose[:2]) @ rot for m in people]).reshape(-1, 2)
        V = np.array([m["v"] @ rot for m in people]).reshape(-1, 2) * self.predict
        for q in Q:
            old = old[np.hypot(*(old - q).T) > 0.4]  # their points move with them
        near = np.vstack([old, self.near]) if len(self.near) else old
        near = near[(near**2).sum(1) < 2.2]
        n = len(S.MOVES)
        v = np.tile(self.speed, (n, 1))
        p = np.zeros((n, 3))
        gap = np.full(n, 9.0)
        crowd = np.full(n, 9.0)
        steps = 15 if len(Q) else 10
        for k in range(1, steps + 1):
            v += 0.35 * (S.MOVES * (1, 0.7, 1) - v)
            C, S_ = np.cos(p[:, 2]), np.sin(p[:, 2])
            p += 0.1 * np.stack(
                [C * v[:, 0] - S_ * v[:, 1], S_ * v[:, 0] + C * v[:, 1], v[:, 2]], -1
            )
            if k == 10:
                at = p.copy()
            if k % 2:
                continue
            b = (
                p[:, None, :2]
                + S.BODY[:, None] * np.stack([np.cos(p[:, 2]), np.sin(p[:, 2])], -1)[:, None]
            )
            if len(near) and k <= 10:
                gap = np.minimum(gap, ((b[:, :, None] - near) ** 2).sum(-1).min((1, 2)))
            if len(Q):
                crowd = np.minimum(
                    crowd,
                    np.sqrt(((b[:, :, None] - (Q + V * (0.1 * k + 0.1))) ** 2).sum(-1)).min((1, 2))
                    + 0.015 * k,
                )
        gap = np.sqrt(gap)
        left = np.hypot(gx - at[:, 0], gy - at[:, 1])
        turn = np.where(
            left < 0.15, 0, np.abs(S.wrap(np.arctan2(gy - at[:, 1], gx - at[:, 0]) - at[:, 2]))
        )
        return S.MOVES[
            np.argmin(
                2 * left
                + 0.5 * turn
                + 6 * np.maximum(0, 0.34 - gap)
                + 60 * np.maximum(0, 0.24 - gap)
                + 5 * np.maximum(0, 0.85 - crowd)
                + 60 * np.maximum(0, 0.52 - crowd)
                + 0.15 * (S.MOVES[:, 0] < 0)
                + 0.1 * np.abs(S.MOVES[:, 1])
            )
        ]


class Walker:
    """A person who strolls between places in the house, through the doorways. They do not look out
    for the robot, but stop if it is right at their feet."""

    def __init__(self, walls, r, start, speed, colour, area):
        self.at = np.array(start, float)
        self.speed = speed
        self.colour = colour
        self.r = r
        self.area = area
        self.path = []
        self.a = 0.0
        self.walls = np.array([w[:4] for w in walls])
        self.grid = None

    def plan(self, solid):
        from heapq import heappop, heappush

        x0, y0, x1, y1 = self.area
        g = 0.15
        X, Y = np.arange(x0, x1, g), np.arange(y0, y1, g)
        B = solid
        P = np.stack(np.meshgrid(X, Y, indexing="ij"), -1)
        d = np.min(
            [np.hypot(*np.moveaxis(np.maximum(np.abs(P - b[:2]) - b[2:4], 0), -1, 0)) for b in B], 0
        )
        ok = d > 0.28
        free = np.argwhere(d > 0.5)
        s = tuple(np.argwhere(ok)[np.argmin(np.hypot(*(P[ok] - self.at).T))])
        while True:
            t = tuple(free[self.r.integers(len(free))])
            if np.hypot(*(np.subtract(t, s))) * g < 2:
                continue
            Q, before, cost = [(0, s)], {s: None}, {s: 0.0}
            while Q:
                _, c = heappop(Q)
                if c == t:
                    break
                for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    q = (c[0] + i, c[1] + j)
                    if 0 <= q[0] < len(X) and 0 <= q[1] < len(Y) and ok[q]:
                        w = cost[c] + np.hypot(i, j) * (1 + 3 * max(0, 0.5 - d[q]))
                        if w < cost.get(q, 1e9):
                            cost[q] = w
                            before[q] = c
                            heappush(Q, (w + np.hypot(q[0] - t[0], q[1] - t[1]), q))
            if t in before:
                while t is not None:
                    self.path.append(P[t])
                    t = before[t]
                return

    def step(self, dt, solid, robot):
        if not len(self.path):
            self.plan(solid)
        d = self.path[-1] - self.at
        n = np.hypot(*d)
        if n < 0.12:
            self.path.pop()
            return
        u = d / n
        e = robot - self.at
        blocked = np.hypot(*e) < 0.55 and e @ u > 0.12
        self.wait = getattr(self, "wait", 0) + 1 if blocked else 0
        if self.wait > 100:
            self.path = []
            self.wait = 0
            return  # two seconds in each other's way: go somewhere else
        if not blocked:
            self.at = self.at + u * self.speed * dt
        self.a += np.clip(S.wrap(np.arctan2(u[1], u[0]) - self.a), -4 * dt, 4 * dt)


class Crowd(Resident):
    """The resident robot, in a house where people walk about."""

    def __init__(self, seed, people, net=None, rooms=None, predict=False, columns=2):
        walls, things = house(seed, 4, columns)
        super().__init__(walls, things, net, seed, rooms=rooms)
        self.map = LivingMap()
        self.map.predict = predict
        r = np.random.default_rng(seed + 5)
        w = np.array([b[:4] for b in walls])
        self.solid = np.array([b[:4] for b in boxes(walls, things)])
        area = (w[:, 0].min(), w[:, 1].min(), w[:, 0].max(), w[:, 1].max())
        self.base = boxes(walls, things)
        self.people = []
        for i, (c, v) in enumerate(people):
            if i == 0:
                at = (1.25, 0.0)
            else:
                while True:
                    at = r.uniform(area[:2], area[2:])
                    if (
                        np.hypot(*at) > 1.8
                        and np.min(
                            np.hypot(
                                *np.maximum(np.abs(at - self.solid[:, :2]) - self.solid[:, 2:], 0).T
                            )
                        )
                        > 0.35
                    ):
                        break
            self.people.append(Walker(walls, r, at, v, c, area))
            self.eye.put(9 - i, "person", c, *at, 0, np.random.default_rng(seed * 10 + i))
        self.gap = []
        self.bumps = 0
        self.touch = False
        self.place()

    def place(self):
        self.dog.set_walls(
            self.base + [(*p.at, R_PERSON * 0.75, R_PERSON * 0.75, 1.65) for p in self.people]
        )
        [self.eye.move(9 - i, *p.at, p.a) for i, p in enumerate(self.people)]

    def tick(self, plan):
        x, y, a = self.dog.pose
        me = np.array([x, y])
        nose = np.array([np.cos(a), np.sin(a)])
        for p in self.people:
            p.step(0.02, self.solid, me + nose * np.clip((p.at - me) @ nose, -0.32, 0.32))
        self.place()
        super().tick(plan)
        g = (
            min(
                np.hypot(*(p.at - me - nose * np.clip((p.at - me) @ nose, -0.3, 0.3)))
                for p in self.people
            )
            - R_PERSON
            - 0.14
        )
        self.gap.append(g)
        t = g < 0.02
        self.bumps += t and not self.touch
        self.touch = t or (self.touch and g < 0.1)

    def remember(self, kind, *a):
        kind == "person" or super().remember(
            kind, *a
        )  # people move about: they are not part of the furniture

    def shadow(self, colour, keep=1.15):
        v = self._shadow(colour, keep)
        m = self.map
        c, s = (
            np.cos(m.pose[2]),
            np.sin(m.pose[2]),
        )  # whoever comes within arm's length: make room first
        for o in m.movers:
            q = o["at"] + 0.4 * o["v"] - m.pose[:2]
            q = np.array([c * q[0] + s * q[1], c * q[1] - s * q[0]])
            e = q - (np.clip(q[0], -0.3, 0.3), 0)
            if o["n"] >= 2 and np.hypot(*e) < 0.62:
                u = -e / max(np.hypot(*e), 0.05)
                w = m.move(c * u[0] - s * u[1], s * u[0] + c * u[1])
                if hasattr(self, "last") and self.since < 15:
                    a = S.wrap(np.arctan2(*(self.last - m.pose[:2])[::-1]) - m.pose[2])
                    w = np.r_[
                        np.clip(u * (0.35, 0.25), -0.25, 0.35), np.clip(2 * a, -1.1, 1.1)
                    ]  # step aside, but keep looking at them
                return w
        return v

    def _shadow(self, colour, keep):
        """One decision: stay about a metre behind the person in this colour."""
        m = self.map
        me = m.pose[:2]
        f = [b for b in self.boxes if b[0] == "person" and b[1] == colour and b[3]]
        if f:
            b = max(f, key=lambda b: (b[2][2] - b[2][0]) * (b[2][3] - b[2][1]))
            u = ((b[2][0] + b[2][2]) / 2 - 112) / 144.3
            c, s = np.cos(m.pose[2]), np.sin(m.pose[2])
            q = np.array([b[3] + 0.1, -u * b[3]])
            at = me + (c * q[0] - s * q[1], s * q[0] + c * q[1])
            near = [o for o in m.movers if np.hypot(*(o["at"] - at)) < 0.7]
            at = min(near, key=lambda o: np.hypot(*(o["at"] - at)))["at"] if near else at
            v = (
                (at - self.last) / max(self.since, 1) / 0.2
                if hasattr(self, "last")
                else np.zeros(2)
            )
            self.v = 0.7 * getattr(self, "v", np.zeros(2)) + 0.3 * np.clip(v, -1.2, 1.2)
            self.last = at.copy()
            self.since = 0
        else:  # out of the camera's sight: the laser may still have them
            self.since = getattr(self, "since", 0) + 1
            if not hasattr(self, "last"):
                return np.array([0, 0, 0.8])
            near = [
                o
                for o in m.movers
                if o["n"] > 3 and np.hypot(*(o["at"] - self.last - 0.2 * self.v)) < 0.5
            ]
            if near and self.since < 15:
                at = min(near, key=lambda o: np.hypot(*(o["at"] - self.last)))["at"]
                self.last = at.copy()
        aim = self.last + self.v * (min(self.since, 5) * 0.2 if self.since else 0)
        d = aim - me
        n = np.hypot(*d)
        a = S.wrap(np.arctan2(d[1], d[0]) - m.pose[2])
        if not self.since:
            self.gone = None
        if (
            self.since > 6 and (n < 1.0 or self.gone is not None or self.since > 60)
            # arrived where they were last seen: look the way they went, all round, then go and search
        ):
            if self.gone is None:
                self.gone = self.since
                self.side = (
                    1.0 if np.sin(np.arctan2(self.v[1], self.v[0]) - m.pose[2]) > 0 else -1.0
                )
            if self.since - self.gone < 33:
                return np.array([0, 0, 1.1 * self.side])
            if (self.since - self.gone) % 120 == 40:
                m.viewed[:] = False  # people move, so rooms it has seen are worth another look
            v = self.explore()
            return np.array([0, 0, 1.1 * self.side]) if v is None else v
        if n < keep and self.since <= 6:
            if n < 0.9:
                w = m.move(*(-d / n * 0.9))
                return np.r_[
                    w[:2], np.clip(2 * a, -1.1, 1.1) if abs(a) < 2 else w[2]
                ]  # too close: back away, still facing them
            return np.array([0, 0, np.clip(2.5 * a, -1.1, 1.1)])
        if self.k % 20 == 0 or not len(m.path):
            m.survey()
            M = np.argwhere(np.isfinite(m.cost) & (m.space >= S.TIGHT * 0.9))
            M = M if len(M) else np.array([m.cell(me)])
            e = np.hypot(*(m.mid(M) - aim).T)
            m.path = m.route(
                tuple(M[np.argmin(np.maximum(e - 0.8, 0) * 3 + 0.05 * m.cost[tuple(M.T)])])
            )
        v = np.array(self.follow_path())
        return v if abs(a) < 0.9 or self.since else np.r_[v[:2] * 0.5, np.clip(2 * a, -1.1, 1.1)]


def follow(seed, net, rooms, seconds=60, others=2, watch=None):
    r = np.random.default_rng(seed)
    g = Crowd(
        seed,
        [("red", 0.5)] + [(c, r.uniform(0.3, 0.6)) for c in ("blue", "green")[:others]],
        net,
        rooms,
    )
    near = []
    lost = 0
    while g.k * 0.02 < seconds and not g.dog.fallen:
        g.tick(lambda: g.shadow("red"))
        d = np.hypot(*(g.people[0].at - g.dog.pose[:2]))
        near.append(d)
        lost = lost + 1 if d > 3 else 0
        if watch:
            watch(g)
        if lost > 1000:
            break
    near = np.array(near)
    return dict(
        close=float((near < 2.2).mean()),
        distance=float(np.median(near)),
        at_end=bool(near[-1] < 2.5),
        bumps=int(g.bumps),
        nearest=float(min(g.gap)),
        fell=bool(g.dog.fallen),
    ), g


def cross(seed, net, rooms, predict, people=4, watch=None):
    """Patrol between far corners of the house for 60 s while people wander."""
    r = np.random.default_rng(seed)
    g = Crowd(
        seed,
        [(c, r.uniform(0.5, 0.9)) for c in ("red", "blue", "green", "yellow")[:people]],
        net,
        rooms,
        predict,
        3,
    )
    w = np.array([b[:4] for b in g.base])
    hi = w[:, :2].max(0) - 0.8
    lo = w[:, :2].min(0) + 0.8
    goals = [np.array(q) for q in ((hi[0], 0), (0, 0))]
    goals = [(hi[0], hi[1]), (lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1])]
    k = [0]
    done = [0]

    def plan():
        v = g.go(np.array(goals[k[0] % 4]), 0.6, False)
        if v is None:
            k[0] += 1
            done[0] += 1
            return np.zeros(3)
        return v

    while g.k < 3000 and not g.dog.fallen:
        g.tick(plan)
        if watch:
            watch(g)
    return dict(
        places=done[0],
        bumps=int(g.bumps),
        fell=bool(g.dog.fallen),
        close=float((np.array(g.gap) < 0.15).mean()),
    ), g


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    net, R = load(), Rooms(10)
    what, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
    f = "trained/vision/follow.json"
    try:
        out = json.load(open(f))
    except OSError:
        out = {}
    if what == "follow":
        q = [follow(8200 + i, net, R)[0] for i in range(n)]
        out["follow"] = dict(
            runs=n,
            still_with_them_at_the_end=sum(x["at_end"] for x in q),
            share_of_time_close=float(np.mean([x["close"] for x in q])),
            distance=float(np.median([x["distance"] for x in q])),
            bumps=sum(x["bumps"] for x in q),
            falls=sum(x["fell"] for x in q),
        )
        print(out["follow"])
    else:
        for name, p in (("predicting", True), ("not predicting", False)):
            q = [cross(8100 + i, net, R, p)[0] for i in range(n)]
            out[name] = dict(
                minutes=n,
                places=sum(x["places"] for x in q),
                bumps=sum(x["bumps"] for x in q),
                falls=sum(x["fell"] for x in q),
            )
            print(name, out[name], flush=True)
    json.dump(out, open(f, "w"), indent=1)
