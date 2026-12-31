"""SLAM with the camera alone: no laser, no odometry, no gyro. And a comparison with the laser on
the same walks.

  python -m robodog.vision.visual_slam test [n]
      several houses: camera only, camera with loop closing, laser, counting steps
  python -m robodog.vision.visual_slam map out.png        draw one of them

How it works, for a depth camera like the one on a real Go2:
  1. find up to 900 distinctive corners in the picture (ORB) and pair them with those of the last
  key picture
  2. the depth picture turns every corner into a 3D point. The movement that lines up the two clouds
  is how the camera moved (RANSAC, then least squares)
  3. keep a key picture every 25 cm or 12 degrees
  4. when a new key picture looks like an old one, the robot has been here before. Tie the two
  together, and spread the error over the whole loop (a pose graph)
  5. draw the depth pictures from the corrected places: that is the map"""

import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from robodog.navigation import slam as S
from robodog.navigation.slam import to_map
from robodog.vision.house import Resident, house, ray
from robodog.vision.rooms import SPOT, Rooms
from robodog.vision.rooms import H as H0
from robodog.vision.rooms import W as W0

Z = 2
H, W = (
    Z * H0,
    Z * W0,
)  # 448 x 320 pixels: sharper than the detector's pictures, still less than a real depth camera
cv2.setNumThreads(1)
V, U = np.mgrid[:H, :W]
RAYS = ray((V + 0.5) / Z - 0.5, (U + 0.5) / Z - 0.5)


def wallpaper(R, seed=0, n=17):
    """Give the walls pictures and patterns. A camera cannot find its way along bare white walls:
    neither can a real one."""
    import mujoco

    m, r = R.m, np.random.default_rng(seed)
    for name in [f"art{i}" for i in range(n)]:
        t = m.texture(name).id
        h, w, c = m.tex_height[t], m.tex_width[t], m.tex_nchannel[t]
        im = np.full((h, w, 3), 215, np.uint8)
        for _ in range(h):
            x, y = r.integers(w), r.integers(h)
            a, b = r.integers(6, 34, 2)
            cv2.rectangle(
                im,
                (int(x), int(y)),
                (int(x + a), int(y + b)),
                [int(v) for v in r.integers(20, 240, 3)],
                -1,
            )
        m.tex_data[m.tex_adr[t] : m.tex_adr[t] + h * w * c] = im.reshape(-1)
        for q in (R.ren, R.dep, R.seg, R.sharp.a, R.sharp.b):
            q._gl_context.make_current()
            mujoco.mjr_uploadTexture(m, q._mjr_context, t)
    ids = [m.material(f"art{i}").id for i in range(n)]
    for i in range(len(R.walls)):
        m.geom_matid[R.box0 + i] = ids[i % n]


def se2(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], S.wrap(a[2] + b[2])])


def between(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    d = b[:2] - a[:2]
    return np.array([c * d[0] + s * d[1], c * d[1] - s * d[0], S.wrap(b[2] - a[2])])


class VisualSlam:
    BACK, NEED, SEQ, LOOP = (2, 3, 5), 30, 40, 30

    def __init__(self, loops=True):
        self.orb = cv2.ORB_create(900, 1.2, 6, fastThreshold=8)
        self.pair = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.loops = loops
        self.keys = []
        self.pose = np.zeros(3)
        self.links = []
        self.lost = 0
        self.closed = 0
        self.vel = np.zeros(3)

    def features(self, pic, depth, r):
        g = cv2.cvtColor(pic, cv2.COLOR_RGB2GRAY)
        k, d = self.orb.detectAndCompute(g, None)
        if d is None:
            return np.zeros((0, 3)), np.zeros((0, 32), np.uint8)
        q = np.array([p.pt for p in k]).round().astype(int)
        z = depth[q[:, 1], q[:, 0]]
        z = z + r.normal(size=len(z)) * (0.004 + 0.006 * z**2)
        ok = (z > 0.25) & (z < 6)
        return RAYS[q[ok, 1], q[ok, 0]] * z[ok, None] + SPOT, d[ok]

    def motion(self, A, B, guess=None):
        """The movement that lines up two pictures: (forward, left, turn), and how many corners
        agree. The legs tilt the camera a little, so tilt is solved for too."""
        if len(A[0]) < 12 or len(B[0]) < 12:
            return None, 0
        m = [
            p[0]
            for p in self.pair.knnMatch(B[1], A[1], k=2)
            if len(p) == 2 and p[0].distance < 0.8 * p[1].distance
        ]
        if len(m) < 10:
            return None, 0
        P, Q = B[0][[x.queryIdx for x in m]], A[0][[x.trainIdx for x in m]]
        r = np.random.default_rng(0)
        best = np.zeros(len(P), bool)
        far = np.linalg.norm(P, axis=1)
        tol = 0.02 + 0.008 * far**2
        trust = (
            1 / (0.01 + 0.006 * far**2) ** 2
        )  # near points are measured much better than far ones

        def fit(p, q, w):
            w = w[:, None] / w.sum()
            a, b = (w * p).sum(0), (w * q).sum(0)
            u, _, v = np.linalg.svd((w * (p - a)).T @ (q - b))
            D = np.diag([1, 1, np.sign(np.linalg.det(v.T @ u.T))])
            R = v.T @ D @ u.T
            return R, b - R @ a

        for _ in range(150):
            i = r.choice(len(P), 3, False)
            if np.linalg.norm(np.cross(P[i[1]] - P[i[0]], P[i[2]] - P[i[0]])) < 0.02:
                continue
            R, t = fit(P[i], Q[i], trust[i])
            if R[2, 2] < 0.93:
                continue
            k = np.linalg.norm(P @ R.T + t - Q, axis=1) < tol
            if k.sum() > best.sum():
                best = k
        if best.sum() < 10:
            return None, int(best.sum())
        for _ in range(3):
            R, t = fit(P[best], Q[best], trust[best])
            best = np.linalg.norm(P @ R.T + t - Q, axis=1) < tol
        return np.array([t[0], t[1], np.arctan2(R[1, 0], R[0, 0])]), int(best.sum())

    def see(self, pic, depth, r, now):
        f = self.features(pic, depth, r)
        if not self.keys:
            self.add(f, depth, now, None)
            return
        K = self.keys[-1]
        m, n = self.motion(K["f"], f)
        if m is not None and np.hypot(*m[:2]) < 1.0 and abs(m[2]) < 1.2:
            self.step = m
            new = se2(K["pose"], m)
            self.vel = between(self.pose, new)
            self.pose = new
            self.lost = 0
        else:
            self.lost += 1
            self.pose = se2(self.pose, self.vel * 0.7)
            self.step = between(K["pose"], self.pose)
            n = 0  # nothing to go by: carry on as before for a moment
        if np.hypot(*self.step[:2]) > 0.25 or abs(self.step[2]) > 0.21 or n < 25:
            self.add(f, depth, now, n)

    def add(self, f, depth, now, n):
        k = len(self.keys)
        self.keys.append(
            dict(
                f=f,
                pose=self.pose.copy(),
                t=now,
                depth=depth[2 * Z :: 4 * Z, 2 * Z :: 4 * Z].copy(),
            )
        )
        if k:
            self.links.append((k - 1, k, self.step, 0.3 if not n else min(n, 80) / self.SEQ))
        if not self.loops:
            return
        for i in [
            k - b for b in self.BACK
        ]:  # also tie it to a few pictures before the last one: one bad match then matters less
            if i >= 0:
                m, c = self.motion(self.keys[i]["f"], f)
                if (
                    m is not None
                    and c >= 25
                    and np.hypot(*between(m, between(self.keys[i]["pose"], self.pose))[:2]) < 0.3
                ):
                    self.links.append((i, k, m, min(c, 80) / self.SEQ))
        if k and k % 6 == 0:
            self.relax()
        if k < 12 or len(f[0]) < 40:
            return
        near = [
            i
            for i in range(k - 10)
            if np.hypot(*(self.keys[i]["pose"][:2] - self.pose[:2])) < 1.6
            and abs(S.wrap(self.keys[i]["pose"][2] - self.pose[2])) < 0.7
        ]
        near.sort(key=lambda i: np.hypot(*(self.keys[i]["pose"][:2] - self.pose[:2])))
        ok = False
        for i in near[:4]:
            m, n = self.motion(self.keys[i]["f"], f)
            e = (
                None if m is None else between(m, between(self.keys[i]["pose"], self.pose))
            )  # it must also roughly agree with where it thinks it is
            if (
                m is not None
                and n >= self.NEED
                and np.hypot(*m[:2]) < 1.5
                and np.hypot(*e[:2]) < 0.6
                and abs(e[2]) < 0.35
            ):
                self.links.append((i, k, m, min(n, 80) / self.LOOP))
                ok = True
                self.closed += 1
        if ok:
            self.relax()

    def relax(self):
        """The pose graph: move all key pictures so that every link fits as well as possible."""
        X = np.array([k["pose"] for k in self.keys])
        n = len(X)
        A = np.array([(a, b) for a, b, *_ in self.links])
        Z = np.array([l[2] for l in self.links])
        w = np.array([l[3] for l in self.links])[:, None] * (1, 1, 2.5)

        def f(x):
            x = np.vstack([X[:1], x.reshape(-1, 3)])
            a, b = x[A[:, 0]], x[A[:, 1]]
            c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
            d = b - a
            return (
                w
                * np.stack(
                    [
                        c * d[:, 0] + s * d[:, 1] - Z[:, 0],
                        c * d[:, 1] - s * d[:, 0] - Z[:, 1],
                        S.wrap(d[:, 2] - Z[:, 2]),
                    ],
                    -1,
                )
            ).ravel()

        J = lil_matrix((3 * len(A), 3 * (n - 1)), dtype=int)
        for i, (a, b) in enumerate(A):
            for q in (a, b):
                if q:
                    J[3 * i : 3 * i + 3, 3 * q - 3 : 3 * q] = 1
        x = least_squares(
            f, X[1:].ravel(), jac_sparsity=J, loss="soft_l1", f_scale=0.1, max_nfev=12
        ).x
        X[1:] = x.reshape(-1, 3)
        for k, p in zip(self.keys, X):
            k["pose"] = p
        self.pose = X[-1].copy()

    def grid(self):
        """The map, drawn from the corrected places. The nose bobs while walking, so every picture
        first finds the floor in itself, and measures heights from there."""
        O = np.zeros((S.NX, S.NY))
        rays = RAYS[2 * Z :: 4 * Z, 2 * Z :: 4 * Z]
        for K in self.keys:
            d = K["depth"]
            P = rays * d[..., None] + SPOT
            ok = d < 3.5
            x, y, z = P[..., 0], P[..., 1], P[..., 2] + 0.29
            f = ok & (np.abs(z) < 0.1 + 0.1 * d)
            q = np.zeros(3)
            for tol in (0.12, 0.06, 0.04, 0.03):
                if f.sum() < 40:
                    break
                q = np.linalg.lstsq(np.stack([x[f], y[f], np.ones(f.sum())], -1), z[f], rcond=None)[
                    0
                ]
                f = ok & (np.abs(z - q[0] * x - q[1] * y - q[2]) < tol)
            h = z - q[0] * x - q[1] * y - q[2]
            far = np.hypot(x, y)
            wall = ok & (h > 0.10) & (h < 0.7)
            near = np.where(wall, far, 9.0).min(0)
            reach = np.where(ok & (np.abs(h) < 0.05), far, 0).max(0)
            c, s = np.cos(K["pose"][2]), np.sin(K["pose"][2])

            def mark(u, v, add):
                i, j = (
                    np.floor((a - o) / S.CELL).astype(int)
                    for a, o in (
                        (K["pose"][0] + c * u - s * v, S.X0),
                        (K["pose"][1] + s * u + c * v, S.Y0),
                    )
                )
                k = (i >= 0) & (j >= 0) & (i < S.NX) & (j < S.NY)
                O.reshape(-1)[np.unique(i[k] * S.NY + j[k])] += add

            r = np.arange(0.3, 3.5, 0.04)[:, None]
            u, v = x[-1] / far[-1], y[-1] / far[-1]
            free = r < np.minimum(np.maximum(reach, np.where(near < 9, near, 0)), near) - 0.06
            mark((r * u)[free], (r * v)[free], -0.4)
            w = wall & (far < near + 0.08)
            mark(x[w], y[w], 0.9)
        return np.clip(O, -4, 5)


class Camera:
    def __init__(self, R):
        import mujoco

        self.R = R
        self.a, self.b = mujoco.Renderer(R.m, H, W), mujoco.Renderer(R.m, H, W)
        self.b.enable_depth_rendering()

    def __call__(self):
        return [self.R.shoot(r) for r in (self.a, self.b)]  # from wherever the robot looked last


def walk(seed, R, seconds=80):
    """One exploration, steered by the laser map. The camera methods watch the same pictures and
    must work out the path by themselves."""
    walls, things = house(seed, columns=2)
    import robodog.vision.house as Hs

    keep = Hs.detect
    Hs.detect = lambda *a: [[]]
    g = Resident(walls, things, 1, seed, rooms=R)
    R.sharp = getattr(R, "sharp", None) or Camera(R)
    wallpaper(R, seed)
    origin = g.dog.pose
    a, b = VisualSlam(True), VisualSlam(False)
    r = np.random.default_rng(seed)
    T = []
    home = [False]

    def plan():
        v = None if home[0] else g.explore()
        if v is None and not home[0]:
            home[0] = True
        return g.go(np.zeros(2), 0.3, False) if home[0] else v

    while g.k * 0.02 < seconds:
        g.tick(plan)
        if g.k % 5 == 1:
            g.eye.look(g.dog.d.qpos[:19])
            pic, dep = R.sharp()
            [q.see(pic, dep, r, g.k) for q in (a, b)]
            T.append(
                (
                    *to_map(origin, g.dog.pose),
                    *a.pose[:2],
                    *b.pose[:2],
                    *g.map.pose[:2],
                    *g.map.dead[:2],
                )
            )
        if g.k % 10 == 1 and home[0] and g.idle:
            break
    Hs.detect = keep
    T = np.array(T)
    e = lambda c: np.hypot(*(T[:, c : c + 2] - T[:, :2]).T)
    return (
        dict(
            metres=float(np.hypot(*np.diff(T[:, :2], axis=0).T).sum()),
            **{
                n: (float(np.sqrt((e(c) ** 2).mean())), float(e(c)[-1]))
                for n, c in (
                    ("camera", 2),
                    ("camera, no loop closing", 4),
                    ("laser", 6),
                    ("counting steps", 8),
                )
            },
            loops=a.closed,
        ),
        a,
        b,
        g,
        T,
        walls,
    )


if __name__ == "__main__":
    R = Rooms(10, art=17)
    if sys.argv[1] == "test":
        out = []
        for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
            out.append(walk(9000 + i, R)[0])
            print(i, out[-1], flush=True)
        s = {
            n: dict(
                average_error_cm=round(100 * float(np.median([q[n][0] for q in out])), 1),
                error_at_the_end_cm=round(100 * float(np.median([q[n][1] for q in out])), 1),
                worst_run_cm=round(100 * float(np.max([q[n][0] for q in out])), 1),
            )
            for n in ("camera", "camera, no loop closing", "laser", "counting steps")
        }
        s["metres walked, typical"] = round(float(np.median([q["metres"] for q in out])), 1)
        s["houses"] = len(out)
        print(json.dumps(s, indent=1))
        json.dump(s, open("trained/vision/visual_slam.json", "w"), indent=1)
    else:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        s, a, b, g, T, walls = walk(int(sys.argv[3]) if len(sys.argv) > 3 else 9000, R)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
        for q, O, c, name in ((ax[0], a.grid(), 2, "Camera only"), (ax[1], g.map.odds, 6, "Laser")):
            q.imshow(
                np.where(O > 0.5, 0.15, np.where(O < 0, 1, 0.86)).T,
                cmap="gray",
                vmin=0,
                vmax=1,
                origin="lower",
                extent=[S.X0, S.X0 + S.NX * S.CELL, S.Y0, S.Y0 + S.NY * S.CELL],
            )
            q.plot(*T[:, :2].T, color="#9a9892", lw=3, label="True path")
            q.plot(*T[:, c : c + 2].T, color="#257de0", lw=1.4, label="Where it thought it was")
            w = np.array([x[:4] for x in walls])
            q.set_xlim(w[:, 0].min() - 0.5, w[:, 0].max() + 0.5)
            q.set_ylim(w[:, 1].min() - 0.5, w[:, 1].max() + 0.5)
            q.set_title(
                f"{name}: {100 * s['camera' if c == 2 else 'laser'][0]:.0f} cm off on average",
                loc="left",
            )
            q.set_xlabel("metres")
        ax[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncols=2)
        fig.savefig(sys.argv[2], dpi=120)
        print(s)
