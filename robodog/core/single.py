"""One robot, without PyTorch or Gymnasium: the simulator, the steering brain and its sensors. Used
by the ROS 2 nodes and the newer demos.

dog = SingleDog(walls); dog.order(0.6, 0, 0.3); dog.step()"""

import os

import mujoco
import numpy as np

from robodog.core.robot import HERE, HOME, N_BOXES, SUBSTEPS, build_model
from robodog.core.senses import ACTION_SCALE, CTRL_DT, make_obs, quat_rotmat


class Brain:
    """A trained network as plain matrix multiplications. File: made by python -m
    robodog.tools.export_numpy"""

    def __init__(self, path="trained/numpy/steer.npz"):
        z = np.load(path if os.path.exists(path) else os.path.join(HERE, path))
        self.L = [(z[f"w{i}"], z[f"b{i}"]) for i in range(3)]

    def __call__(self, x):
        for i, (w, b) in enumerate(self.L):
            x = x @ w.T + b
            if i < 2:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


class SingleDog:
    def __init__(self, walls=(), brain=None, model=None, seed=0, height=0.9, start=(0.0, 0.0, 0.0)):
        """walls: (x, y, half width, half depth[, height]) each"""
        self.m = m = model or build_model()
        self.d = mujoco.MjData(m)
        self.r = np.random.default_rng(seed)
        self.brain = brain or Brain()
        self.first = m.geom("obs0").id
        self.set_walls(walls, height)
        self.act = np.zeros(12)
        self.cmd = np.zeros(3)
        self.want = np.zeros(3)
        self.t = 0.0
        self.drift = self.r.uniform([-0.06, -0.06, -0.01], [0.06, 0.06, 0.01])
        self.extra = []
        x, y, a = start
        self.d.qpos[:7] = x, y, 0.29, np.cos(a / 2), 0, 0, np.sin(a / 2)
        self.d.qpos[7:19] = HOME
        mujoco.mj_forward(m, self.d)
        self.flat = np.zeros((1, N_BOXES, 5))
        self.flat[..., 0] = -100

    def set_walls(self, walls, height=0.9):
        self.walls = np.array(
            [(*w[:4], w[4] if len(w) > 4 else height) for w in walls], float
        ).reshape(-1, 5)
        for i in range(N_BOXES):
            g = self.first + i
            x, y, a, b, h = self.walls[i] if i < len(self.walls) else (0, 0, 0.1, 0.1, -10)
            size = np.array([a, b, abs(h) / 2])
            self.m.geom_size[g], self.m.geom_pos[g] = size, (x, y, h / 2)
            self.m.geom_rbound[g] = np.linalg.norm(size)
            self.m.geom_aabb[g] = [0, 0, 0, *size]

    def order(self, forward, sideways, turn):
        self.want = np.array([forward, sideways, turn], float)

    def step(self, targets=None):
        """20 ms. The steering brain walks, unless you give joint targets yourself."""
        d = self.d
        self.cmd += np.clip(self.want - self.cmd, (-0.05, -0.03, -0.1), (0.05, 0.03, 0.1))
        self.t += CTRL_DT
        if targets is None:
            o = make_obs(
                d.qpos[None, :19], d.qvel[None, :18], self.act[None], np.array([self.t]), self.flat
            )
            o[:, 9:11] = 0
            x = np.zeros(8)
            x[:3] = self.cmd
            x[3] = np.abs(self.cmd).sum() < 0.05
            self.act = np.clip(self.brain(np.r_[o[0], x]), -5, 5)
            targets = HOME + ACTION_SCALE * self.act
        d.ctrl[:12] = targets
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.m, d)

    def trick(self, name):
        """One 20 ms step of a learned trick: stand (on the back legs), spin or dance."""
        self.trickster = getattr(self, "trickster", None) or Brain("trained/numpy/tricks.npz")
        d = self.d
        self.t += CTRL_DT / 2
        o = make_obs(
            d.qpos[None, :19], d.qvel[None, :18], self.act[None], np.array([self.t]), self.flat
        )
        o[:, 9:11] = 0
        x = np.zeros(8)
        x[{"stand": 4, "spin": 5, "dance": 6}[name]] = 1
        self.act = np.clip(self.trickster(np.r_[o[0], x]), -5, 5)
        act, self.cmd, self.t = self.act, self.cmd * 0, self.t - CTRL_DT
        self.step(HOME + ACTION_SCALE * act)

    def get_up(self):
        """One 20 ms step of getting back onto four feet, from any position."""
        self.riser = getattr(self, "riser", None) or Brain("trained/numpy/getup.npz")
        d = self.d
        o = make_obs(
            d.qpos[None, :19], d.qvel[None, :18], self.act[None], np.array([self.t]), self.flat
        )
        o[:, 9:11] = 0
        x = np.zeros(8)
        x[3] = 1
        act = np.clip(self.riser(np.r_[o[0], x]), -5, 5) * np.tile([3.0, 1.5, 1.5], 4)
        self.cmd = self.cmd * 0
        self.act = act
        self.step(HOME + ACTION_SCALE * act)

    @property
    def pose(self):
        p = self.d.qpos
        w, x, y, z = p[3:7]
        return np.array([p[0], p[1], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])

    @property
    def fallen(self):
        return quat_rotmat(self.d.qpos[None, 3:7])[0, 2, 2] < 0.4

    def speed(self):
        a = self.pose[2]
        v = self.d.qvel
        return np.array(
            [np.cos(a) * v[0] + np.sin(a) * v[1], -np.sin(a) * v[0] + np.cos(a) * v[1], v[5]]
        )

    def odometry(self):
        return (
            self.speed() * (1 + self.drift[0], 1 + self.drift[1], 1)
            + (0, 0, self.drift[2])
            + self.r.normal(0, 0.05, 3)
        )  # imperfect, as a real one is

    def laser(self, rays=240, far=4.0, noise=0.015, others=()):
        """Distances all round, starting behind the robot and going anticlockwise. others: more
        boxes to see, such as another robot"""
        x, y, t = self.pose
        a = t + 2 * np.pi * np.arange(rays) / rays - np.pi
        u = np.stack([np.cos(a), np.sin(a)], -1)[:, None] + 1e-9
        B = np.vstack(
            [
                self.walls[self.walls[:, 4] > 0.3, :4],
                *[np.reshape(o, (-1, 4)) for o in (*others, *self.extra)],
            ]
        )
        p, q = (B[:, :2] - B[:, 2:] - (x, y)) / u, (B[:, :2] + B[:, 2:] - (x, y)) / u
        n, f = np.minimum(p, q).max(-1), np.maximum(p, q).min(-1)
        r = np.where((n > 0) & (f > n), n, far).min(1, initial=far)
        return np.where(r < far, np.maximum(0.05, r + self.r.normal(0, noise, rays)), far)
