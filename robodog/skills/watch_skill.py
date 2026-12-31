"""Watch any skill.

  python -m robodog.skills.watch_skill gaps
      live 3D window (macOS: mjpython -m robodog.skills.watch_skill gaps)
python -m robodog.skills.watch_skill gaps --video out.mp4"""

import argparse
import time

import mujoco
import numpy as np

from robodog.core import robot
from robodog.skills.evaluate_skill import DIR, brain, skill
from robodog.skills.skills import SKILLS, place

# skill: (options, seconds, camera distance, camera angle, camera tilt)
SHOTS = {
    "steer": (dict(level=1.0), 14, 2.6, 130, -28),
    "gaps": (dict(level=1.0), 9, 3.2, 110, -14),
    "slopes": (dict(level=1.0, kinds=["ramps"]), 14, 3.0, 110, -12),
    "ice": (dict(level=1.0, kinds=["ice"]), 8, 2.4, 120, -16),
    "run": (dict(level=1.0), 5, 2.8, 110, -10),
    "getup": (dict(level=1.0), 4, 1.9, 130, -18),
    "onebrain": (dict(level=0.75, kinds=["medley"]), 20, 3.0, 110, -14),
    "stand": (dict(level=1.0, kinds=["stand"]), 5, 2.2, 120, -10),
    "spin": (dict(level=1.0, kinds=["spin"]), 5, 2.0, 120, -25),
    "dance": (dict(level=1.0, kinds=["dance"]), 5, 1.9, 125, -14),
    "carry": (dict(level=1.0, kinds=["hurdles"]), 12, 2.2, 115, -16),
    "crawl": (dict(level=1.0), 13, 2.2, 105, -6),
    "findway": (dict(level=1.0), 40, 9.6, 90, -66),
    "camera": (dict(level=1.0), 14, 2.5, 115, -16),
    "real": (dict(level=1.0), 10, 2.6, 130, -28),
    "backflip": (dict(level=1.0), 2.6, 2.4, 95, -6),
}
DRIVE = [
    (0, 0, 0),
    (0.8, 0, 0),
    (0.6, 0, 0.9),
    (0.6, 0, -0.9),
    (0, 0, 1.2),
    (0, 0.35, 0),
    (-0.5, 0, 0),
]  # what the steering demo asks for, 2 s each


class Show:
    def __init__(self, name, seed=1, policy=None, **opt):
        self.name, (o, self.seconds, self.dist, self.az, self.el) = name, SHOTS[name]
        o = {**o, **opt}
        self.k = 0
        file = {
            "ice": "slopes",
            "stand": "tricks",
            "spin": "tricks",
            "dance": "tricks",
            "findway": "steer",
        }.get(name, name)
        if name == "camera":
            import torch

            from robodog.core.env import DogEnv
            from robodog.skills import camera

            self.net = camera.Student()
            self.net.load_state_dict(torch.load(f"{DIR}/camera.pt"))
            self.h = None
            self.cam = camera
            self.e = DogEnv(1, seed=seed, max_seconds=99, noise=False, **{"kinds": ["stairs"], **o})
            self.vis = robot.build_model(visual=True)
        else:
            if name == "findway":
                from stable_baselines3 import PPO

                from robodog.navigation import find_way

                cls = find_way.FindWay
                self.nav = PPO.load(f"{DIR}/navigator.zip", device="cpu")
            else:
                cls = SKILLS[file][0]
            self.e = cls(
                1, seed=seed, max_seconds=99, noise=name in ("getup", "findway", "real"), **o
            )
            if name in ("steer", "real"):
                self.e.auto = False
                self.e.draw = lambda i: self.e.command(i, np.zeros(3))
            if name == "real":
                self.e.fixed_severity = 1.0
            self.vis = (cls.build or robot.build_model)(visual=True)
            self.b = brain(policy) if policy else skill(file)
        self.o = self.e.reset()
        self.d = mujoco.MjData(self.vis)
        first = self.vis.geom("obs0").id
        if name == "camera":
            for a in ("geom_size", "geom_pos", "geom_rgba", "geom_rbound", "geom_aabb"):
                getattr(self.vis, a)[first : first + 24] = getattr(self.e.models[0], a)[
                    first : first + 24
                ]
        else:
            place(self.vis, first, self.e.boxes_i)
        self.vis.mat_specular[:] *= 0.3
        self.vis.mat_reflectance[:] = 0
        self.vis.vis.map.shadowclip = 2.0  # cleaner shadows
        if name == "findway":
            b = self.e.B[0]
            b = b[b[:, 0] > -50]
            self.middle = (
                (b[:, :2] - b[:, 2:]).min(0) / 2 + (b[:, :2] + b[:, 2:]).max(0) / 2 - [0.4, 0]
            )
            self.trail = []
            g = self.e.goal[0]
            k = first + 23
            self.vis.geom_type[k] = mujoco.mjtGeom.mjGEOM_CYLINDER
            self.vis.geom_pos[k] = [*g, 0.01]
            self.vis.geom_size[k] = [0.45, 0.01, 0]
            self.vis.geom_rgba[k] = [0.2, 0.7, 0.35, 1]
            self.vis.geom_contype[k] = 0
        self.sync()
        self.x = float(self.d.qpos[0])
        self.y = 0.0

    def sync(self):
        n = self.vis.nq
        self.d.qpos[:] = self.e.state[0, 1 : 1 + n]
        self.d.qvel[:] = self.e.state[0, 1 + n : 1 + n + self.vis.nv]
        mujoco.mj_forward(self.vis, self.d)

    def step(self):
        """-> True when the run is over."""
        if self.name in ("steer", "real"):
            self.e.command(0, np.array(DRIVE[min(self.k // 100, 6)], float))
            self.o = self.e._obs()
        if self.name == "findway" and self.k % 10 == 0:
            self.e.navigate(self.nav)
            self.o = self.e._obs()
        if self.name == "camera":
            import torch

            if self.k % 5 == 0:
                self.pic = self.cam.photo(self.e.qpos, self.e.packed)
            with torch.no_grad():
                a, _, self.h = self.net(
                    torch.from_numpy(self.o[:, :49].copy())[:, None],
                    torch.from_numpy(self.pic)[:, None],
                    self.h,
                )
            a = a[:, 0].numpy()
        else:
            a = self.b(self.o)
        old = self.e._reset_one
        self.over = False

        def freeze(i):
            self.over = True
            self.fell = self.e.stats[-1][3]  # keep the last picture instead of starting again

        self.e._reset_one = freeze
        self.o, _, _, _ = self.e.step(a)
        self.e._reset_one = old
        self.k += 1
        self.sync()
        return self.over

    def camera(self, c):
        self.x += (self.d.qpos[0] - self.x) * (0.4 if self.name == "run" else 0.08)
        self.y += (self.d.qpos[1] - self.y) * 0.08
        z = (
            max(0.25, float(self.d.qpos[2]) * 0.6 + 0.1)
            if self.name in ("gaps", "slopes")
            else 0.28
        )
        c.lookat[:] = [*self.middle, 0] if self.name == "findway" else [self.x + 0.1, self.y, z]
        c.distance, c.azimuth, c.elevation = self.dist, self.az, self.el

    def mark(self, scene):
        """Orange dots along the path through the maze."""
        if self.name != "findway":
            return
        p = self.d.qpos[:2].copy()
        if not self.trail or np.hypot(*(p - self.trail[-1])) > 0.2:
            self.trail.append(p)
        for q in self.trail[-(scene.maxgeom - scene.ngeom) :]:
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.045, 0.004, 0]),
                np.array([*q, 0.008]),
                np.eye(3).ravel(),
                np.array([0.96, 0.45, 0.19, 1], np.float32),
            )
            scene.ngeom += 1

    def frames(self, seconds=None, size=(1280, 720), after=0.6):
        r = mujoco.Renderer(self.vis, size[1], size[0])
        c = mujoco.MjvCamera()
        left = None
        while self.k * 0.02 < (seconds or self.seconds) and left != 0:
            over = self.step()
            if over and left is None:
                left = int(after / 0.02)
            if left:
                left -= 1
            if self.k % 2 == 0:
                self.camera(c)
                r.update_scene(self.d, c)
                self.mark(r.scene)
                yield r.render()
        r.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("skill", choices=SHOTS)
    p.add_argument("--video")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--policy", help="try your own trained file")
    a = p.parse_args()
    s = Show(a.skill, a.seed, a.policy)
    if a.video:
        import imageio

        w = imageio.get_writer(a.video, fps=25, quality=8, macro_block_size=8)
        for f in s.frames():
            w.append_data(f)
        w.close()
    else:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(s.vis, s.d) as v:
            while v.is_running():
                t = time.time()
                over = s.step()
                s.camera(v.cam)
                v.sync()
                time.sleep(max(0, 0.02 - (time.time() - t)))
                if over or s.k * 0.02 > s.seconds:
                    a.seed += 1
                    break
