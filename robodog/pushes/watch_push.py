"""The old and the new brain, side by side, taking the same pushes.

python -m robodog.pushes.watch_push out.mp4 [--brain steer] [--seed 3]"""

import argparse

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robodog.core import robot
from robodog.pushes import push_test
from robodog.skills.skills import SKILLS, place

PUSHES = [
    (1.5, 1.2, "left"),
    (4.0, 1.2, "right"),
    (6.5, 1.6, "left"),
    (9.0, 1.6, "right"),
    (11.5, 2.0, "left"),
    (14.0, 2.0, "front"),
]  # time, m/s, which side
SECONDS, W, H = 17, 640, 560


def play(brain, name, seed):
    cls = SKILLS[name][0]
    e = cls(1, level=1.0, seed=seed, max_seconds=99, noise=False)
    e.auto = False
    e.draw = lambda i: e.command(i, np.zeros(3))
    o = e.reset()
    vis = (cls.build or robot.build_model)(visual=True)
    place(vis, vis.geom("obs0").id, e.boxes_i)
    vis.mat_specular[:] *= 0.3
    vis.mat_reflectance[:] = 0
    vis.vis.map.shadowclip = 2.0
    d = mujoco.MjData(vis)
    r = mujoco.Renderer(vis, H, W)
    c = mujoco.MjvCamera()
    c.distance, c.azimuth, c.elevation = 2.3, 150, -20
    at = None
    down = 0
    e._reset_one = lambda i: None  # after a fall, leave it on the ground
    for k in range(int(SECONDS * 50)):
        t = k * 0.02
        e.command(0, np.array([0.6 if t > 0.5 else 0, 0, 0.0]))
        o = e._obs()
        for when, v, side in PUSHES:
            if k == round(when * 50):
                q = e.qpos[0, 3:7]
                y = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                a = np.array(push_test.SIDES[side]) * v
                e.qvel[0, :2] += [
                    np.cos(y) * a[0] - np.sin(y) * a[1],
                    np.sin(y) * a[0] + np.cos(y) * a[1],
                ]
        a = brain(o) * (0 if down else 1)
        _, _, done, _ = e.step(a)
        down |= bool(done[0])
        n = vis.nq
        d.qpos[:] = e.state[0, 1 : 1 + n]
        mujoco.mj_forward(vis, d)
        at = d.qpos[:2].copy() if at is None else at + 0.1 * (d.qpos[:2] - at)
        if k % 2 == 0:
            c.lookat[:] = [*at, 0.25]
            r.update_scene(d, c)
            yield r.render().copy(), down
    r.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--brain", default="steer")
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    font = lambda s: ImageFont.truetype(matplotlib_font(), s)

    def matplotlib_font():
        import matplotlib

        return matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf"

    big, small = font(24), font(19)
    runs = [
        play(push_test.load(push_test.path(a.brain, d)), a.brain, a.seed)
        for d in ("trained/before_push", "trained")
    ]
    w = imageio.get_writer(a.out, fps=25, quality=8, macro_block_size=8)
    for i, ((x, fx), (y, fy)) in enumerate(zip(*runs)):
        im = Image.new("RGB", (1280, 640), "white")
        im.paste(Image.fromarray(x), (0, 80))
        im.paste(Image.fromarray(y), (640, 80))
        g = ImageDraw.Draw(im)
        t = i / 25
        now = [f"Push from the {s}: {v} m/s" for when, v, s in PUSHES if when <= t < when + 1.4]
        for X, name, fell in ((20, "Before", fx), (660, "After push training", fy)):
            g.text((X, 10), name, fill="#191919", font=big)
            g.text(
                (X, 45),
                "Fell over" if fell else now[0] if now else "Walking",
                fill="#c43d1b" if fell else "#257de0" if now else "#666666",
                font=small,
            )
        w.append_data(np.asarray(im))
    w.close()
    print("before fell:", bool(fx), " after fell:", bool(fy))
