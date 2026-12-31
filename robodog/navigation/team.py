"""Two or more robots map one house together.

  python -m robodog.navigation.team test [n]
      one robot against two, on the same new houses
  python -m robodog.navigation.team video out.mp4 [house]

Each robot starts in a different room and draws its own map. Nobody tells them where the others are.
They compare maps: the same red chair and the same blue
box on both maps show how one map fits on the other. After that they share what they have seen, and
split up what is still unknown."""

import json
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

from robodog.navigation import slam as S
from robodog.vision.detector import load
from robodog.vision.follow import LivingMap
from robodog.vision.house import ROOM_X, ROOM_Y, Resident, boxes, house
from robodog.vision.rooms import Rooms

move = lambda T, p: (
    np.asarray(p) @ np.array([[np.cos(T[2]), np.sin(T[2])], [-np.sin(T[2]), np.cos(T[2])]]) + T[:2]
)  # T: (x, y, turn) puts their map on mine
back = lambda T: np.r_[-move((0, 0, -T[2]), T[:2]), -T[2]]


class SharedMap(LivingMap):
    def __init__(self):
        super().__init__()
        self.theirs = np.zeros((S.NX, S.NY))
        self.busy = []

    def survey(self):
        keep = self.odds
        self.odds = np.where(np.abs(keep) > 0.3, keep, self.theirs)
        super().survey()
        self.odds = keep

    def edge(self):
        cost = self.cost
        if self.busy:
            i, j = np.indices(cost.shape)
            far = np.min(
                [
                    np.hypot(S.X0 + (i + 0.5) * S.P - b[0], S.Y0 + (j + 0.5) * S.P - b[1])
                    for b in self.busy
                ],
                0,
            )
            self.cost = cost + 3 * np.maximum(
                0, 3 - far
            )  # leave those places to the one already going there
        to = super().edge()
        self.cost = cost
        return to


def fit(a, b):
    """How does map b go on map a? From things that both have seen: at least two of them. Then slide
    it until the walls agree. -> (x, y, turn) or None"""
    A, B = a.known(5), b.known(5)
    P = [
        (p["at"], q["at"])
        for p in A
        for q in B
        if (p["kind"], p["colour"]) == (q["kind"], q["colour"])
    ]
    if len(P) < 2:
        return None
    wall = np.argwhere(b.map.odds > 0.5) * S.CELL + (S.X0, S.Y0) + S.CELL / 2
    free = np.argwhere(b.map.odds < -1)[::23] * S.CELL + (S.X0, S.Y0)
    near = distance_transform_edt(a.map.odds <= 0.5) * S.CELL
    best, top = None, -1e9

    def score(T):
        i, j, ok = a.map.at(*move(T, wall).T)
        known = ok & (np.abs(a.map.odds[i, j]) > 0.3)
        agree = np.exp(-(near[i, j] ** 2) / 0.01)[known]
        i, j, ok = a.map.at(*move(T, free).T)
        clash = (a.map.odds[i, j][ok] > 0.5).mean() if ok.any() else 1
        return (agree.mean() if known.sum() > 60 else 0) - 4 * clash

    for i in range(len(P)):
        for j in range(i):
            (p, q), (r, s) = P[i], P[j]
            u, v = r - p, s - q
            if np.hypot(*u) < 0.8 or abs(np.hypot(*u) - np.hypot(*v)) > 0.35:
                continue
            t = S.wrap(np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0]))
            T = np.r_[(p + r) / 2 - move((0, 0, t), (q + s) / 2), t]
            c = score(T)
            if c > top:
                best, top = T, c
    if best is None:
        return None
    step, turn = 0.08, 0.06
    while step > 0.01:
        N = best + np.array(
            [(step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, turn), (0, 0, -turn)]
        )
        c = [score(T) for T in N]
        k = int(np.argmax(c))
        if c[k] > top:
            best, top = N[k], c[k]
        else:
            step /= 2
            turn /= 2
    return best if top > 0.55 else None


def warp(a, b, T):
    """Map b, redrawn in a's frame."""
    i, j = np.indices(a.shape)
    p = np.stack([S.X0 + (i + 0.5) * S.CELL, S.Y0 + (j + 0.5) * S.CELL], -1).reshape(-1, 2)
    q = move(back(T), p)
    i, j = np.floor((q - (S.X0, S.Y0)) / S.CELL).astype(int).T
    ok = (i >= 0) & (j >= 0) & (i < S.NX) & (j < S.NY)
    out = np.zeros(len(p))
    out[ok] = b[i[ok], j[ok]]
    return out.reshape(a.shape)


class Team:
    def __init__(self, seed, n, net, rooms):
        walls, things = house(seed, 6)
        r = np.random.default_rng(seed)
        W = np.array([w[:4] for w in walls])
        lo = W[:, :2].min(0)
        base = boxes(walls, things)
        solid = np.array([b[:4] for b in base])
        self.base, self.dogs, self.starts, self.fits, self.t = base, [], [], {}, 0
        spots = [(0.0, 0.0, 0.0)]
        while len(spots) < n:
            p = lo + r.uniform(0.5, 1, 2) * (3 * ROOM_X, 2 * ROOM_Y) * (1, 1)
            p = np.r_[p, r.uniform(-3, 3)]
            if (
                np.hypot(*p[:2]) > 4
                and np.hypot(*np.maximum(np.abs(p[:2] - solid[:, :2]) - solid[:, 2:], 0).T).min()
                > 0.45
            ):
                spots.append(p)
        for i, s in enumerate(spots):
            g = Resident(walls, things, net, seed + 100 * i, rooms=rooms, start=s)
            g.map = SharedMap()
            self.dogs.append(g)
            self.starts.append(np.array(s))
        [
            g.eye.put(k, *things[k][:5], np.random.default_rng(100 * seed + k))
            for g in self.dogs[:1]
            for k in range(len(things))
        ]

    def share(self):
        D = self.dogs
        for i, a in enumerate(D):
            a.map.theirs[:] = 0
            a.map.busy = []
            for j, b in enumerate(D):
                if i == j:
                    continue
                if (i, j) not in self.fits or self.t % 1000 == 0:
                    T = fit(a, b)
                    if T is not None:
                        self.fits[i, j], self.fits[j, i] = T, back(T)
                        self.met = getattr(self, "met", self.t * 0.02)
                T = self.fits.get((i, j))
                if T is not None:
                    w = warp(a.map.odds, b.map.odds, T)
                    a.map.theirs = np.where(np.abs(w) > np.abs(a.map.theirs), w, a.map.theirs)
                    a.map.busy += [
                        move(T, b.map.target if b.map.target is not None else b.map.pose[:2])
                    ]

    def tick(self):
        if self.t and self.t % 100 == 0:
            self.share()
        P = [g.dog.pose for g in self.dogs]
        for i, g in enumerate(self.dogs):
            if len(self.dogs) > 1 and self.t % 5 == 0:
                g.dog.set_walls(
                    self.base
                    + [
                        (
                            x,
                            y,
                            0.3 * abs(np.cos(a)) + 0.13 * abs(np.sin(a)),
                            0.3 * abs(np.sin(a)) + 0.13 * abs(np.cos(a)),
                            0.42,
                        )
                        for k, (x, y, a) in enumerate(P)
                        if k != i
                    ]
                )
            m = g.map
            done = m.complete
            g.tick(lambda: None if m.complete else m.decide(np.zeros(2)))
            if done and not m.complete:
                m.complete = True
        self.t += 1

    @property
    def fallen(self):
        return any(g.dog.fallen for g in self.dogs)

    def seen(self):
        """How much of the house the team's best map covers, in square metres."""
        return max(
            float(((np.where(np.abs(g.map.odds) > 0.3, g.map.odds, g.map.theirs)) < 0).sum())
            * S.CELL**2
            for g in self.dogs
        )


def run(seed, n, net, rooms, limit=240, watch=None):
    T = Team(seed, n, net, rooms)
    finished = None
    while T.t * 0.02 < limit and not T.fallen:
        T.tick()
        if watch:
            watch(T)
        if T.t % 10 == 1 and all(g.map.complete for g in T.dogs):
            finished = T.t * 0.02
            break
    e = None
    if n > 1 and (0, 1) in T.fits:
        true = S.to_map(T.starts[0], T.starts[1])
        e = float(np.hypot(*(T.fits[0, 1][:2] - true)))
    return dict(
        seconds=finished,
        area=round(T.seen(), 1),
        fell=T.fallen,
        met=getattr(T, "met", None),
        fit_error=e,
    ), T


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    net, R = load(), Rooms(10)
    if sys.argv[1] == "test":
        out = {1: [], 2: []}
        for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 15):
            for n in (1, 2):
                out[n].append(run(9500 + i, n, net, R)[0])
                print(i, n, out[n][-1], flush=True)
        for a, b in zip(out[1], out[2]):
            if b["area"] < 0.9 * a["area"]:
                b["seconds"] = None  # stopped early, with part of the house missing: does not count
        both = [(a, b) for a, b in zip(out[1], out[2]) if a["seconds"] and b["seconds"]]
        f = [b["fit_error"] for b in out[2] if b["fit_error"] is not None]
        s = dict(
            houses=len(out[1]),
            one_finished=sum(a["seconds"] is not None for a in out[1]),
            two_finished=sum(a["seconds"] is not None for a in out[2]),
            one_seconds=round(float(np.mean([a["seconds"] for a, _ in both])), 1),
            two_seconds=round(float(np.mean([b["seconds"] for _, b in both])), 1),
            found_each_other=len(f),
            map_fit_error_cm=round(100 * float(np.median(f)), 1) if f else None,
            falls=sum(a["fell"] for a in out[1] + out[2]),
        )
        print(s)
        json.dump(s, open("trained/navigation/team.json", "w"), indent=1)
    else:
        from robodog.navigation.watch_team import film

        film(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 9500, net, R)
