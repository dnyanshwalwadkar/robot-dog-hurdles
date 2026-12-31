"""Video of two robots mapping one house: the house from above, and the first robot's map with what
the second one told it."""

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from robodog.navigation import slam as S
from robodog.navigation.team import move, run
from robodog.vision.film import BLUE, INK, ORANGE, PAPER, font

GREEN = "#1f9d61"


def film(out, seed, net, R, speed=3):
    w = imageio.get_writer(out, fps=25, quality=8, macro_block_size=8)
    m = R.m
    m.vis.map.shadowclip = 3.0
    m.vis.quality.shadowsize = 8192
    m.mat_reflectance[:] = 0
    m.mat_rgba[m.material("grid").id, :3] *= 0.9
    ren = mujoco.Renderer(m, 720, 800)
    d2 = mujoco.MjData(m)
    only = mujoco.MjvOption()
    only.geomgroup[:] = 0
    only.geomgroup[2] = 1
    cam = mujoco.MjvCamera()
    cam.elevation, cam.azimuth = -68, 90
    pert = mujoco.MjvPerturb()
    last = [None]

    def watch(T):
        if T.t % (2 * speed):
            return
        W = np.array([b[:4] for b in R.walls])
        lo, hi = W[:, :2].min(0), W[:, :2].max(0)
        cam.lookat[:] = *(lo + hi) / 2, 0
        cam.distance = 9.6
        a, b = T.dogs
        R.d.qpos[:] = a.dog.d.qpos[:19]
        mujoco.mj_kinematics(m, R.d)
        mujoco.mj_camlight(m, R.d)
        ren.update_scene(R.d, cam)
        d2.qpos[:] = b.dog.d.qpos[:19]
        mujoco.mj_kinematics(m, d2)
        mujoco.mjv_addGeoms(m, d2, only, pert, mujoco.mjtCatBit.mjCAT_ALL, ren.scene)
        im = Image.new("RGB", (1280, 720), PAPER)
        im.paste(Image.fromarray(ren.render()), (0, 0))
        D = ImageDraw.Draw(im)
        fitted = T.fits.get((0, 1))
        text = (
            "They found out how their maps fit"
            if fitted is not None
            else "Two robots, two maps, no idea where the other one is"
        )
        f = font(21, "-Bold")
        D.rounded_rectangle((20, 20, 48 + D.textlength(text, font=f), 62), 10, fill=INK)
        D.text((34, 28), text, font=f, fill="white")
        for k, g in enumerate((a, b)):
            y0 = 8 + 356 * k
            mine = "Blue robot" if k == 0 else "Green robot"
            share = fitted is not None
            D.text(
                (812, y0),
                f"{mine}'s map" + (" (tinted: told by the other)" if share else ""),
                font=font(14, "-Bold"),
                fill=INK,
            )
            q = g.map
            own = np.abs(q.odds) > 0.3
            O = np.where(own, q.odds, q.theirs)
            c = np.full((*O.shape, 3), 214, np.uint8)
            c[O < 0] = 255
            c[(O < 0) & ~own] = (205, 236, 219) if k == 0 else (207, 226, 250)
            c[O > 0.5] = 40
            seen = np.argwhere(O != 0)
            z = (
                max(
                    2,
                    min(
                        3,
                        int(
                            min(456 / max(np.ptp(seen[:, 0]), 1), 324 / max(np.ptp(seen[:, 1]), 1))
                        ),
                    ),
                )
                if len(seen)
                else 3
            )
            cx, cy = ((seen.min(0) + seen.max(0)) // 2) if len(seen) else (60, 160)
            nx, ny = 456 // z, 324 // z
            pad = np.full((O.shape[0] + 400, O.shape[1] + 400, 3), 214, np.uint8)
            pad[200:-200, 200:-200] = c
            i, j = cx + 200 - nx // 2, cy + 200 - ny // 2
            t = Image.fromarray(pad[i : i + nx, j : j + ny].transpose(1, 0, 2)[::-1]).resize(
                (456, 324), Image.NEAREST
            )
            E = ImageDraw.Draw(t)
            px = lambda p: (
                (p[0] - S.X0) / S.CELL * z - (i - 200) * z,
                324 - ((p[1] - S.Y0) / S.CELL - (j - 200)) * z,
            )
            for pose, col in (
                (q.pose, (BLUE, GREEN)[k]),
                *(
                    [
                        (
                            np.r_[
                                move(T.fits[k, 1 - k], T.dogs[1 - k].map.pose[:2]),
                                T.dogs[1 - k].map.pose[2] + T.fits[k, 1 - k][2],
                            ],
                            (GREEN, BLUE)[k],
                        )
                    ]
                    if share
                    else []
                ),
            ):
                x, y = px(pose)
                E.polygon(
                    [
                        (x + r * np.cos(pose[2] + v), y - r * np.sin(pose[2] + v))
                        for r, v in ((14, 0), (11, 2.5), (11, -2.5))
                    ],
                    fill=col,
                )
            if len(q.path) > 1:
                E.line([px(p) for p in q.path], fill=ORANGE, width=3)
            im.paste(t, (812, y0 + 22))
        D.text((34, 684), f"{T.t * 0.02:.0f} s", font=font(20, "-Bold"), fill=INK)
        last[0] = np.asarray(im)
        w.append_data(last[0])

    r, T = run(seed, 2, net, R, watch=watch)
    print(r)
    [w.append_data(last[0]) for _ in range(40)]
    w.close()
