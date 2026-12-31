"""A small film camera for any simulation here: it follows the robot and writes a caption."""

import imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

font = lambda s, b="": ImageFont.truetype(
    matplotlib.get_data_path() + f"/fonts/ttf/DejaVuSans{b}.ttf", s
)


class Shot:
    def __init__(
        self, out, m, size=(1280, 720), far=2.4, tilt=-22, turn=60, speed=1, fps=25, every=0.02
    ):
        m.vis.global_.offwidth, m.vis.global_.offheight = (
            max(size[0], m.vis.global_.offwidth),
            max(size[1], m.vis.global_.offheight),
        )
        m.vis.map.shadowclip = 2.0
        m.mat_reflectance[:] = 0
        m.mat_specular[:] *= 0.4
        self.ren = mujoco.Renderer(m, size[1], size[0])
        self.w = (
            imageio.get_writer(out, fps=fps, quality=8, macro_block_size=8)
            if isinstance(out, str)
            else out
        )
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation, self.cam.azimuth = far, tilt, turn
        self.skip = max(1, round(speed / fps / every))
        self.k = 0
        self.at = None
        self.frame = None
        self.spin = 0.0

    def __call__(self, d, look, text="", note="", ghost=None):
        """ghost: another copy of the robot to draw as well"""
        self.k += 1
        if self.k % self.skip:
            return
        look = np.asarray(look, float)
        self.at = look if self.at is None else self.at + 0.08 * (look - self.at)
        self.cam.lookat[:] = self.at
        self.cam.azimuth += self.spin
        self.ren.update_scene(d, self.cam)
        ghost is not None and self.also(ghost)
        im = Image.fromarray(self.ren.render())
        D = ImageDraw.Draw(im)
        if text:
            f = font(26, "-Bold")
            D.rounded_rectangle((24, 24, 56 + D.textlength(text, font=f), 74), 10, fill="#1b2733")
            D.text((40, 33), text, font=f, fill="white")
        if note:
            f = font(18)
            w = D.textlength(note, font=f)
            D.rounded_rectangle((24, im.height - 60, 52 + w, im.height - 22), 10, fill="white")
            D.text((38, im.height - 52), note, font=f, fill="#1b2733")
        self.frame = np.asarray(im)
        self.w.append_data(self.frame)

    def also(self, d):
        o = mujoco.MjvOption()
        o.geomgroup[:] = 0
        o.geomgroup[2] = 1
        mujoco.mjv_addGeoms(
            self.ren.model if hasattr(self.ren, "model") else self.ren._model,
            d,
            o,
            mujoco.MjvPerturb(),
            mujoco.mjtCatBit.mjCAT_ALL,
            self.ren.scene,
        )

    def hold(self, s, fps=25):
        [self.w.append_data(self.frame) for _ in range(int(s * fps))]

    def close(self):
        self.ren.close()
        self.w.close()
