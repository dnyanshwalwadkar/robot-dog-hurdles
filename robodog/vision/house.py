"""A house to explore: six rooms, doorways, and everyday objects. Plus the robot that lives in it:
laser map, camera, detector and an object memory."""

import numpy as np

from robodog.core.robot import N_BOXES
from robodog.core.single import SingleDog
from robodog.navigation import slam as S
from robodog.vision.detector import colour_of, detect, load
from robodog.vision.rooms import CLASSES, COLOURS, SIZE, SPOT, UP, F, H, Rooms, W

ROOM_X, ROOM_Y, T, GAP = 3.0, 2.8, 0.05, 0.5  # room size, half a wall, half a doorway


def house(seed=0, things=8, columns=3):
    """-> walls (x, y, half sizes, height), things (kind, colour, x, y, turned). The robot starts in
    the first room, at 0, 0. No two things are alike."""
    r = np.random.default_rng(seed)
    X, Y, sx, sy = columns, 2, 1.0, 1.4
    x0, y0 = -sx, -sy
    side = r.integers(2)
    if side:
        y0 -= ROOM_Y
    L, D = X * ROOM_X, Y * ROOM_Y
    w = [
        (x0 + L / 2, y0, L / 2 + T, T),
        (x0 + L / 2, y0 + D, L / 2 + T, T),
        (x0, y0 + D / 2, T, D / 2 + T),
        (x0 + L, y0 + D / 2, T, D / 2 + T),
    ]
    doors = []
    links = [((i, j), (i + 1, j)) for i in range(X - 1) for j in range(Y)] + [
        ((i, j), (i, j + 1)) for i in range(X) for j in range(Y - 1)
    ]
    group = {(i, j): (i, j) for i in range(X) for j in range(Y)}
    opened = set()

    def root(a):
        while group[a] != a:
            a = group[a]
        return a

    for k in r.permutation(len(links)):
        a, b = links[k]
        if root(a) != root(b) or (r.random() < 0.5 and len(opened) < X * Y):
            group[root(a)] = root(b)
            opened.add(k)
    for k, (a, b) in enumerate(links):
        along = a[0] == b[0]
        n = ROOM_X if along else ROOM_Y
        c = r.uniform(0.9, n - 0.9)
        x, y = (
            x0 + b[0] * ROOM_X,
            y0 + b[1] * ROOM_Y,
        )  # the wall between a and b starts at this corner of b
        for lo, hi in [(0, c - GAP), (c + GAP, n)] if k in opened else [(0, n)]:
            m, h = (lo + hi) / 2, (hi - lo) / 2
            w.append((x + m, y, h + T, T) if along else (x, y + m, T, h + T))
        if k in opened:
            doors.append((x + c, y) if along else (x, y + c))
    out = []
    used = set()
    tries = 0
    doors = np.array(doors)
    while len(out) < min(things, N_BOXES - len(w)) and tries < 5000:
        tries += 1
        kind = CLASSES[r.integers(5)]
        col = list(COLOURS)[r.integers(6)]
        i, j = r.integers(X), r.integers(Y)
        s = SIZE[kind][0]
        m = s + 0.25
        x, y = x0 + (i + r.random()) * ROOM_X, y0 + (j + r.random()) * ROOM_Y
        fx, fy = (x - x0) % ROOM_X, (y - y0) % ROOM_Y
        if (
            (kind, col) in used
            or min(fx, ROOM_X - fx) < m
            or min(fy, ROOM_Y - fy) < m
            or max(abs(fx - ROOM_X / 2), abs(fy - ROOM_Y / 2)) < 0.75
            or np.hypot(x, y) < 1.1
            or np.hypot(*(doors - (x, y)).T).min() < 1.0
            or any(np.hypot(x - o[2], y - o[3]) < 1.0 for o in out)
        ):
            continue  # along the walls, with room to pass
        used.add((kind, col))
        out.append((kind, col, x, y, r.uniform(-3.1, 3.1)))
    return w, out


def boxes(walls, things):
    return [(*w[:4], 0.9) for w in walls] + [
        (x, y, SIZE[k][0] * 0.8, SIZE[k][0] * 0.8, SIZE[k][1]) for k, _, x, y, _ in things
    ]


class HouseMap(S.Slam):
    """The laser map, plus low things that only the camera sees, plus which floor the camera has
    already looked at."""

    def __init__(self, memory=None):
        super().__init__(memory)
        self.low = np.zeros((S.NX, S.NY))
        self.viewed = np.zeros((S.NX // 2, S.NY // 2), bool)
        self.near = np.zeros((0, 2))

    def survey(self):
        keep = self.odds
        low = self.low > 1.0
        self.odds = np.where(low, np.maximum(keep, 1.0), keep)
        super().survey()
        self.odds = keep

    def scan(self, r):
        super().scan(r)
        self.wall_hits = self.hits

    far = 3.2

    def camera(self, floor_pts, low_pts, fov=0.6):
        """Points from the depth camera in the robot's frame: floor, and things 6 to 60 cm high."""
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        M = np.array([[c, s], [-s, c]])
        for pts, add in ((floor_pts, -0.35), (low_pts, 0.5)):
            if len(pts):
                i, j, ok = self.at(*(pts @ M + self.pose[:2]).T)
                u = np.unique(i[ok] * S.NY + j[ok])
                q = self.low.reshape(-1)
                q[u] = np.clip(q[u] + add, -1.5, 3)
        a, b = self.cell(self.pose[:2])
        a, b = 2 * a, 2 * b
        g = np.argwhere(self.low[a - 24 : a + 25, b - 24 : b + 25] > 1.0) + (a - 24, b - 24)
        self.near = (
            (np.array([S.X0, S.Y0]) + (g + 0.5) * S.CELL - self.pose[:2]) @ M.T
            if len(g)
            else np.zeros((0, 2))
        )  # low things nearby, also the ones now below the camera's view
        i, j = np.indices(self.viewed.shape)
        d = np.stack([S.X0 + (i + 0.5) * S.P, S.Y0 + (j + 0.5) * S.P], -1) - self.pose[:2]
        a = np.abs(S.wrap(np.arctan2(d[..., 1], d[..., 0]) - self.pose[2]))
        n = np.hypot(*np.moveaxis(d, -1, 0))
        k = (a < fov) & (n < self.far) & (n > 0.35)
        ray = (
            (np.arctan2(d[..., 1], d[..., 0])[k] - self.pose[2] + np.pi) / (2 * np.pi) * S.RAYS
        ).round().astype(int) % S.RAYS
        self.viewed[k] |= n[k] < self.r[ray] + 0.1

    def move(self, dx, dy):
        keep = self.hits
        self.hits = np.vstack([keep, self.near]) if len(self.near) else keep
        out = super().move(dx, dy)
        self.hits = keep
        return out

    def unseen(self):
        """The nearest place from which to look at floor the camera has not seen yet. None = it has
        looked everywhere."""
        U = (self.state == 1) & ~self.viewed & (self.space > 0.12)
        L, n = S.label(U, np.ones((3, 3)))
        best, to = 1e9, None
        for g in range(1, n + 1):
            G = np.argwhere(L == g)
            if len(G) < 25:
                continue
            c = G[np.argmin(np.hypot(*(G - G.mean(0)).T))]
            M = np.argwhere(np.isfinite(self.cost))
            d = np.hypot(*(M - c).T) * S.P
            k = (d < 1.4) & (self.space[tuple(M.T)] >= S.TIGHT)
            M = M[k]
            for m in M[np.argsort(self.cost[tuple(M.T)])]:
                if self.clear(self.mid(m), self.mid(c), 0):
                    if self.cost[tuple(m)] < best:
                        best, to = self.cost[tuple(m)], (self.mid(m), self.mid(c))
                    break
        return to


def ray(v, u):
    """The direction each pixel looks in, per metre of depth: (ahead, left, up) in the robot's
    frame."""
    y, k, c, s = -(u + 0.5 - W / 2) / F, -(v + 0.5 - H / 2) / F, np.cos(UP), np.sin(UP)
    return np.stack([c - s * k, y, c * k + s], -1)


def cloud(depth, r=None, step=4):
    """Depth picture -> points from the camera. Noise like a real stereo camera."""
    v, u = np.mgrid[step // 2 : H : step, step // 2 : W : step]
    z = depth[v, u].astype(float)
    if r is not None:
        z = z + r.normal(size=z.shape) * (0.004 + 0.006 * z**2)
    return ray(v, u) * z[..., None], z


class Resident:
    """The robot in the house. Everything it decides comes from its laser, its camera, its gyro and
    its rough odometry."""

    def __init__(self, walls, things, net=None, seed=0, memory=None, rooms=None, start=(0, 0, 0)):
        self.net = net or load()
        self.dog = SingleDog(boxes(walls, things), seed=seed, start=start)
        self.map = HouseMap(memory)
        self.eye = rooms or Rooms(10)
        self.eye.set_walls([(*w[:4], 0.9) for w in walls])
        [self.eye.remove(i) for i in range(self.eye.n)]
        self.things = things
        self.r = np.random.default_rng(seed + 1)
        for i, (k, c, x, y, a) in enumerate(things):
            self.eye.put(i, k, c, x, y, a, np.random.default_rng(100 * seed + i))
        self.objects = []
        self.k = 0
        self.want = np.zeros(3)
        self.picture = None
        self.boxes = []
        self.said = ""

    def sense(self):
        """5 times a second: laser, camera, detector"""
        d = self.dog
        m = self.map
        m.r = d.laser()
        m.scan(m.r)
        pic, dep = self.eye.look(d.d.qpos[:19])
        self.picture, self.depth = pic, dep
        p, z = cloud(dep, self.r)
        g = self.points = self.level(p)
        ok = (z < 2.6) & (z > 0.2)
        a = g.reshape(-1, 3)[ok.ravel()]
        m.camera(a[a[:, 2] < 0.04][:, :2], a[(a[:, 2] > 0.07) & (a[:, 2] < 0.6)][:, :2])
        self.boxes = []
        C, S_ = np.cos(m.pose[2]), np.sin(m.pose[2])
        for cl, sure, b in detect(self.net, pic[None], 0.5)[0]:
            x0, y0, x1, y1 = b
            kind = CLASSES[cl]
            if x0 < 2 or x1 > W - 2 or (x1 - x0) * (y1 - y0) < 60:
                self.boxes.append((kind, None, b, None))
                continue  # cut off by the edge: size and place unclear
            col = colour_of(pic, b, kind)
            u, v = np.mgrid[
                int(y0 + 0.2 * (y1 - y0)) : max(int(np.ceil(y1 - 0.1 * (y1 - y0))), int(y0) + 2),
                int(x0 + 0.2 * (x1 - x0)) : max(int(np.ceil(x1 - 0.2 * (x1 - x0))), int(x0) + 2),
            ]
            u, v = np.minimum(u, H - 1).ravel(), np.minimum(v, W - 1).ravel()
            P = self.level(ray(u, v) * dep[u, v][:, None] * (1 + self.r.normal(0, 0.01)))
            P = P[P[:, 2] > 0.05]
            if len(P) < 3 or col is None:
                self.boxes.append((kind, col, b, None))
                continue
            dist = np.quantile(P[:, 0], 0.3)
            self.boxes.append((kind, col, b, dist))
            if dist > 4.5:
                continue
            q = (
                P[P[:, 0] < dist + 0.35][:, :2].mean(0)
                if (P[:, 0] < dist + 0.35).any()
                else P[:, :2].mean(0)
            )
            q = q + q / np.hypot(*q) * SIZE[kind][0] * 0.6
            at = m.pose[:2] + (C * q[0] - S_ * q[1], S_ * q[0] + C * q[1])
            self.remember(kind, col, at, sure / max(dist, 0.5))

    def level(self, p):
        """Camera points -> metres ahead, left and up from the floor, using the gyro for the
        tilt."""
        w, x, y, q = self.dog.d.qpos[3:7]
        pitch, roll = (
            np.arcsin(np.clip(2 * (w * y - q * x), -1, 1)),
            np.arctan2(2 * (w * x + y * q), 1 - 2 * (x * x + y * y)),
        )
        c, s, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
        p = p + SPOT
        y, z = cr * p[..., 1] - sr * p[..., 2], sr * p[..., 1] + cr * p[..., 2]
        return np.stack([c * p[..., 0] + s * z, y, c * z - s * p[..., 0] + 0.29], -1)

    def remember(self, kind, col, at, w):
        near = [o for o in self.objects if np.hypot(*(o["at"] - at)) < 0.6 and o["kind"] == kind]
        if near:
            o = min(near, key=lambda o: np.hypot(*(o["at"] - at)))
            o["w"] = min(o["w"] + w, 8)
            o["at"] = o["at"] + (at - o["at"]) * w / o["w"]
            o["n"] += 1
            o["votes"][col] = o["votes"].get(col, 0) + w
        else:
            self.objects.append(dict(kind=kind, at=np.array(at), w=w, n=1, votes={col: w}))

    def known(self, least=4):
        return [
            dict(kind=o["kind"], colour=max(o["votes"], key=o["votes"].get), at=o["at"], n=o["n"])
            for o in self.objects
            if o["n"] >= least
        ]

    def find(self, kind, colour=None):
        f = [
            o
            for o in self.known()
            if o["kind"] == kind and (colour is None or o["colour"] == colour)
        ]
        return max(f, key=lambda o: o["n"]) if f else None

    def hunt(self, kind, colour=None):
        """Explore until the thing turns up, then walk up to it. A glimpse is enough to go and look
        closer. -> order, None = arrived, False = not here"""
        o = self.find(kind, colour)
        if o:
            self.maybe = None
            self.seen = getattr(self, "seen", None) or self.k * 0.02
            self.said = f"I see {'the' if colour else 'a'} {colour or o['colour']} {kind}"
            return self.go(o["at"])
        name = f"{colour or ''} {kind}".strip()
        m = getattr(self, "maybe", None)
        if m is None:
            m = next(
                (
                    o
                    for o in self.objects
                    if o["kind"] == kind
                    and o["n"] < 4
                    and not o.get("no")
                    and (colour is None or max(o["votes"], key=o["votes"].get) == colour)
                ),
                None,
            )
            self.maybe = m
            self.look_since = self.k
        if m is not None:
            self.said = f"Is that the {name}? Going closer"
            v = self.go(m["at"], 1.1)
            if v is None or self.k - self.look_since > 1000:
                m["wait"] = m.get("wait", 0) + 1
                v = np.zeros(3)
            if m.get("wait", 0) > 8 or self.k - self.look_since > 1000:
                m["no"] = True
                self.maybe = None
            return v
        self.said = f"Looking for the {name}"
        v = self.explore()
        if v is None:
            self.rounds = getattr(self, "rounds", 0) + 1
            close = [
                o
                for o in self.objects
                if o["kind"] == kind
                and o["n"] >= 4
                and o["votes"].get(colour, 0) > 0.3 * max(o["votes"].values())
            ]
            if close:
                o = max(close, key=lambda o: o["votes"][colour])
                o["votes"] = {colour: o["w"]}
                return np.zeros(3)  # the light may have fooled it about the colour
            if self.rounds > 2:
                return False
            self.map.viewed[:] = False
            self.map.far = 2.0
            return np.zeros(3)  # once more, looking from closer
        return v

    # ---- what it can do. Each returns the walking order for the next 0.2 s, or None when finished
    def go(self, at, stop=0.75, face=True):
        """Walk to a place on its own map and stop in front of it."""
        m = self.map
        at = np.asarray(at, float)
        if np.hypot(*(at - getattr(self, "heading_for", at + 9))) > 0.4:
            m.path = np.zeros((0, 2))  # somewhere new: forget the old route
        self.heading_for = at
        d = at - m.pose[:2]
        n = np.hypot(*d)
        a = S.wrap(np.arctan2(d[1], d[0]) - m.pose[2])
        if n < stop:
            return None if not face or abs(a) < 0.2 else np.array([0, 0, np.clip(2 * a, -1, 1)])
        if self.k % 20 == 0 or not len(m.path):
            m.survey()
            M = np.argwhere(np.isfinite(m.cost) & (m.space >= S.TIGHT * 0.9))
            M = M if len(M) else np.array([m.cell(m.pose[:2])])
            e = np.hypot(*(m.mid(M) - at).T)
            m.path = m.route(
                tuple(M[np.argmin(np.maximum(e - stop * 0.85, 0) * 3 + 0.05 * m.cost[tuple(M.T)])])
            )
        if len(m.path) and np.hypot(*(m.path[-1] - m.pose[:2])) < 0.15:
            return (
                None if not face or abs(a) < 0.2 else np.array([0, 0, np.clip(2 * a, -1, 1)])
            )  # as close as it can get
        return self.follow_path()

    def follow_path(self):
        m = self.map
        A, me = m.path, m.pose[:2]
        if not len(A):
            return np.array([0, 0, 0.5])
        i = start = int(np.argmin(np.hypot(*(A - me).T)))
        room = min(0.36, m.space[m.cell(me)] - 0.02)
        while (
            i < len(A) - 1
            and np.hypot(*(A[i + 1] - me)) < 0.6
            and (i < start + 2 or m.clear(me, A[i + 1], room))
        ):
            i += 1
        return m.move(*(A[i] - me))

    def explore(self):
        """Go where the map stops. When the map is finished, go where the camera has not looked."""
        m = self.map
        if not m.complete:
            v = m.decide(np.zeros(2))
            if not m.complete:
                return v
        if self.k % 20 == 0 or not hasattr(self, "look_at"):
            m.survey()
            t = m.unseen()
            self.look_at = t
        if self.look_at is None:
            return None
        spot, there = self.look_at
        d = spot - m.pose[:2]
        if np.hypot(*d) < 0.3:
            e = there - m.pose[:2]
            a = S.wrap(np.arctan2(e[1], e[0]) - m.pose[2])
            if abs(a) < 0.25:
                i, j = np.indices(m.viewed.shape)
                q = m.cell(there)
                m.viewed |= np.hypot(i - q[0], j - q[1]) * S.P < 0.5  # it looked: do not insist
            return np.array([0, 0, np.clip(2 * a, -1, 1)])
        m.path = m.route(m.cell(spot)) if np.isfinite(m.cost[m.cell(spot)]) else m.path
        return self.follow_path()

    def tick(self, plan):
        """20 ms of life. plan() is asked 5 times a second."""
        self.map.odometry(self.dog.odometry(), 0.02)
        if self.k % 10 == 0:
            self.sense()
            v = plan()
            self.idle = v is None
            self.want = np.zeros(3) if v is None else v
        self.dog.order(*self.want)
        self.dog.step()
        self.k += 1
