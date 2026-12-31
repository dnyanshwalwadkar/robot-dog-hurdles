"""Video of the robot next to the map it is drawing: first exploring, then again from memory.

python -m robodog.navigation.watch_slam out.mp4 [maze number]"""

import sys

import imageio
import matplotlib
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from robodog.core import robot
from robodog.navigation import slam as S
from robodog.skills.skills import place

H, W, SPEED = 640, 760, 3  # the video runs at three times real speed
font = lambda s, b="": ImageFont.truetype(
    matplotlib.get_data_path() + f"/fonts/ttf/DejaVuSans{b}.ttf", s
)


def picture(m, goal, box):
    """The robot's map as an image, with its route and both positions."""
    n = 520
    img = np.where(m.odds > 0.5, 45, np.where(m.odds < 0, 255, 205)).astype(np.uint8).T[::-1]
    z = n / box[2]
    px = lambda p: (float((p[0] - box[0]) * z), float(n - (p[1] - box[1]) * z))
    a, b = (box[0] - S.X0) / S.CELL, S.NY - (box[1] - S.Y0) / S.CELL - box[2] / S.CELL
    im = (
        Image.fromarray(img)
        .transform(
            (n, n),
            Image.AFFINE,
            (box[2] / S.CELL / n, 0, a, 0, box[2] / S.CELL / n, b),
            fillcolor=205,
        )
        .convert("RGB")
    )
    d = ImageDraw.Draw(im)
    x, y = px(goal)
    d.ellipse((x - 11, y - 11, x + 11, y + 11), fill="#2fb45a")
    if len(m.path) > 1:
        d.line([px(p) for p in m.path], fill="#f47230", width=4)
    for p, c, f in ((m.dead, "#d8472f", None), (m.pose, "#257de0", "#257de0")):
        x, y = px(p)
        q = [
            (x + r * np.cos(p[2] + t), y - r * np.sin(p[2] + t))
            for r, t in ((15, 0), (12, 2.5), (12, -2.5))
        ]
        d.polygon(q, fill=f, outline=c, width=3)
    return im


if __name__ == "__main__":
    out, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    torch.set_num_threads(1)
    p = PPO.load("trained/skills/steer.zip", device="cpu")
    w = imageio.get_writer(out, fps=25, quality=8, macro_block_size=8)
    vis = robot.build_model(visual=True)
    r = c = None
    shown = {"n": 0, "times": [], "box": None}
    data = mujoco.MjData(vis)
    vis.mat_specular[:] *= 0.3
    vis.mat_reflectance[:] = 0
    vis.vis.map.shadowclip = 2.0

    class Filmed(S.World):
        def course(self, i):
            o = super().course(i)
            shown["env"] = self
            shown["n"] = 0
            return o

    S.World = Filmed
    decide = S.Slam.decide

    def look(self, goal):
        shown["slam"], shown["goal"] = self, goal
        return decide(self, goal)

    S.Slam.decide = look

    def legs(o):
        global r, c
        e, k = shown["env"], shown["n"]
        shown["n"] += 1
        if k == 0:
            B = e.B[0]
            B = B[B[:, 0] > -50]
            place(vis, vis.geom("obs0").id, e.boxes_i)
            r = r or mujoco.Renderer(vis, H, W)
            c = mujoco.MjvCamera()
            lo, hi = (B[:, :2] - B[:, 2:]).min(0), (B[:, :2] + B[:, 2:]).max(0)
            c.lookat[:] = [*(lo + hi) / 2, 0]
            c.distance, c.azimuth, c.elevation = 1.5 * max(hi - lo), 90, -72
            shown["trail"] = []
            m = (lo + hi) / 2 - e.truth()[:2]
            s = max(hi - lo) * 1.12
            shown["box"] = (m[0] - s / 2, m[1] - s / 2, s)
        q = e.qpos[0]
        if k % 12 == 0:
            shown["trail"].append(q[:2].copy())
        if k % (2 * SPEED) == 0:
            data.qpos[:] = q[: vis.nq]
            mujoco.mj_forward(vis, data)
            r.update_scene(data, c)
            sc = r.scene
            for size, pos, col in [((0.4, 0.004, 0), (*e.goal[0], 0.006), (0.18, 0.7, 0.35, 1))] + [
                ((0.045, 0.004, 0), (*t, 0.01), (0.96, 0.45, 0.19, 1)) for t in shown["trail"]
            ]:
                if sc.ngeom < sc.maxgeom:
                    mujoco.mjv_initGeom(
                        sc.geoms[sc.ngeom],
                        mujoco.mjtGeom.mjGEOM_CYLINDER,
                        np.array(size),
                        np.array(pos),
                        np.eye(3).ravel(),
                        np.array(col, np.float32),
                    )
                    sc.ngeom += 1
            m = shown["slam"]
            im = Image.new("RGB", (W + 560, H + 80), "white")
            im.paste(Image.fromarray(r.render()), (0, 80))
            im.paste(picture(m, shown["goal"], shown["box"]), (W + 20, 80))
            g = ImageDraw.Draw(im)
            g.text(
                (20, 12),
                "First visit: exploring"
                if not m.known and not m.complete
                else "Map finished: walking to the target"
                if not m.known
                else "Second visit: using the map it remembers",
                fill="#191919",
                font=font(24, "-Bold"),
            )
            g.text(
                (20, 46),
                f"{k * 0.02:.0f} s"
                + (f"   (the first visit took {shown['times'][0]:.0f} s)" if m.known else ""),
                fill="#555555",
                font=font(19),
            )
            g.text((W + 20, 12), "The robot's own map", fill="#191919", font=font(24, "-Bold"))
            here = S.to_map(shown["origin"], e.truth())
            f = lambda p: f"{100 * np.hypot(*(p[:2] - here)):.0f} cm"
            g.text(
                (W + 20, 612),
                f"Blue: where it thinks it is. Off by {f(m.pose)}",
                fill="#257de0",
                font=font(19),
            )
            g.text(
                (W + 20, 642),
                f"Red: counting steps alone. Off by {f(m.dead)}",
                fill="#c43d1b",
                font=font(19),
            )
            shown["last"] = np.asarray(im)
            w.append_data(shown["last"])
        return p.predict(o, deterministic=True)[0]

    truth = S.to_map
    S.to_map = lambda origin, x: (shown.__setitem__("origin", origin), truth(origin, x))[1]
    a, _, memory, _ = S.run(legs, 5, seed)
    shown["times"].append(a["seconds"])
    [w.append_data(shown["last"]) for _ in range(25)]
    b, *_ = S.run(legs, 5, seed, memory)
    [w.append_data(shown["last"]) for _ in range(40)]
    w.close()
    print(a, b)
