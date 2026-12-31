"""See your trained robot.
python -m robodog.walk.watch --course mixed --level 0.7
    opens a live 3D window (macOS: use mjpython instead of python)
python -m robodog.walk.watch --course mixed --video out.mp4        saves a video instead
"""

import argparse
import time

import mujoco
import numpy as np
from stable_baselines3 import PPO

from robodog.core import courses
from robodog.core.env import ACTION_SCALE, CTRL_DT, make_obs
from robodog.core.robot import HOME, SUBSTEPS, build_model


class Runner:
    def __init__(self, policy, course, level, seed):
        self.net = PPO.load(policy, device="cpu").policy
        self.m = build_model(visual=True)
        self.d = mujoco.MjData(self.m)
        self.boxes, self.finish = courses.make_course(course, level, np.random.default_rng(seed))
        courses.apply_to_model(self.m, self.boxes, self.m.geom("obs0").id)
        self.packed = courses.pack(self.boxes)[None]
        self.d.qpos[:7] = [0, 0, 0.29, 1, 0, 0, 0]
        self.d.qpos[7:] = HOME
        self.act = np.zeros((1, 12))
        self.t = 0.0
        self.fell = False
        mujoco.mj_forward(self.m, self.d)

    def step(self):
        o = make_obs(
            self.d.qpos[None], self.d.qvel[None], self.act, np.array([self.t]), self.packed
        )
        self.act = np.clip(self.net.predict(o, deterministic=True)[0], -5, 5).astype(float)
        self.d.ctrl[:] = HOME + ACTION_SCALE * self.act[0]
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.m, self.d)
        self.t += CTRL_DT
        up = self.d.body("base").xmat[8]
        self.fell |= bool(up < 0.4)
        return self.fell or self.d.qpos[0] > self.finish


def camera(cam, x, az=125.0):
    cam.lookat[:] = [x + 0.2, 0, 0.22]
    cam.distance = 2.1
    cam.azimuth = az
    cam.elevation = -16


def frames(run, seconds, size=(1280, 720), after=1.0):
    """Yields 25 images per simulated second."""
    r = mujoco.Renderer(run.m, size[1], size[0])
    cam = mujoco.MjvCamera()
    left = None
    x = run.d.qpos[0]
    while run.t < seconds and left != 0:
        if run.step() and left is None:
            left = int(after / CTRL_DT)
        if left:
            left -= 1
        x += (run.d.qpos[0] - x) * 0.1
        if round(run.t / CTRL_DT) % 2 == 0:
            camera(cam, x)
            r.update_scene(run.d, cam)
            yield r.render()
    r.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="trained/policy.zip")
    p.add_argument("--course", default="mixed", choices=courses.KINDS + ["mixed"])
    p.add_argument("--level", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--video")
    a = p.parse_args()
    run = Runner(a.policy, a.course, a.level, a.seed)
    if a.video:
        import imageio

        w = imageio.get_writer(a.video, fps=25, quality=8, macro_block_size=8)
        for f in frames(run, 30):
            w.append_data(f)
        w.close()
    else:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(run.m, run.d) as v:
            while v.is_running():
                t = time.time()
                done = run.step()
                camera(v.cam, run.d.qpos[0])
                v.sync()
                if done:
                    time.sleep(1.5)
                    mujoco.mj_resetDataKeyframe(run.m, run.d, 0)
                    run.t = 0
                    run.fell = False
                    run.act[:] = 0
                time.sleep(max(0, CTRL_DT - (time.time() - t)))
