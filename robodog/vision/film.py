"""Video of the house robot: the room, what its camera sees, and the map in its head.

python -m robodog.vision.film find out.mp4 "red ball" [house]
python -m robodog.vision.film follow out.mp4 [house]"""

import sys

import imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robodog.navigation import slam as S
from robodog.vision.rooms import COLOURS

font = lambda s, b="": ImageFont.truetype(
    matplotlib.get_data_path() + f"/fonts/ttf/DejaVuSans{b}.ttf", s
)
INK, PAPER, BLUE, ORANGE = "#1b2733", "#f6f5f1", "#257de0", "#f47230"
hexa = lambda c: tuple(int(255 * v) for v in COLOURS[c])


class Film:
    def __init__(self, out, R, speed=2, title="", far=4.6, tilt=-52):
        self.R = R
        self.w = imageio.get_writer(out, fps=25, quality=8, macro_block_size=8)
        self.speed = speed
        R.m.vis.quality.shadowsize = 8192
        R.m.mat_rgba[R.m.material("grid").id, :3] *= 0.9
        self.ren = mujoco.Renderer(R.m, 720, 840)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation, self.cam.azimuth = far, tilt, 0
        self.title = title
        self.at = None
        self.box = None
        self.frames = 0
        self.last = None
        R.m.vis.map.shadowclip = 3.0
        R.m.mat_reflectance[:] = 0

    def __call__(self, g):
        if g.k % (2 * self.speed):
            return
        self.last = self.frame(g)
        self.w.append_data(self.last)
        self.frames += 1

    def view(self, g):
        d = self.R.d
        d.qpos[:] = g.dog.d.qpos[:19]
        mujoco.mj_kinematics(self.R.m, d)
        mujoco.mj_camlight(self.R.m, d)
        x, y, a = g.dog.pose
        look = np.array([x + 0.5 * np.cos(a), y + 0.5 * np.sin(a), 0.1])
        self.at = look if self.at is None else self.at + 0.06 * (look - self.at)
        self.cam.lookat[:] = self.at
        self.ren.update_scene(d, self.cam)
        return self.ren.render().copy()

    def frame(self, g):
        im = Image.new("RGB", (1280, 720), PAPER)
        im.paste(Image.fromarray(self.view(g)), (0, 0))
        D = ImageDraw.Draw(im)
        if g.picture is not None:
            k = 424 / 224
            e = Image.fromarray(g.picture).resize((424, 303), Image.LANCZOS)
            q = ImageDraw.Draw(e)
            for kind, col, b, dist in g.boxes:
                c = hexa(col) if col else (255, 255, 255)
                q.rectangle([v * k for v in b], outline=c, width=3)
                t = f"{col or ''} {kind}" + (f" {dist:.1f} m" if dist else "")
                f = font(13, "-Bold")
                w = q.textlength(t, font=f)
                x0 = min(b[0] * k, 424 - w - 8)
                y0 = max(b[1] * k - 18, 0)
                q.rectangle((x0, y0, x0 + w + 8, y0 + 18), fill=c)
                q.text((x0 + 4, y0 + 1), t, font=f, fill="white" if sum(c) < 480 else INK)
            im.paste(e, (848, 34))
        D.text((850, 10), "What its camera sees", font=font(15, "-Bold"), fill=INK)
        D.text((850, 346), "The map it is drawing", font=font(15, "-Bold"), fill=INK)
        im.paste(self.map(g), (848, 370))
        text = g.said
        f = font(23, "-Bold")
        D.rounded_rectangle((20, 20, 48 + D.textlength(text, font=f), 64), 10, fill=INK)
        D.text((34, 28), text, font=f, fill="white")
        if getattr(g, "text", self.title):
            t = f"“{getattr(g, 'text', self.title)}”"
            f = font(18)
            w = D.textlength(t, font=f)
            D.rounded_rectangle((20, 664, 48 + w, 702), 10, fill="white")
            D.text((34, 672), t, font=f, fill=INK)
        return np.asarray(im)

    def map(self, g, n=(424, 340)):
        m = g.map
        k = np.argwhere(m.odds != 0) * S.CELL + (S.X0, S.Y0)
        lo, hi = (
            (k.min(0) - 0.4, k.max(0) + 0.4) if len(k) else (np.array([-2, -2]), np.array([2, 2]))
        )
        mid = (lo + hi) / 2
        z = min(n[0] / (hi - lo)[0], n[1] / (hi - lo)[1])
        t = np.array([*mid, z])
        self.box = t if self.box is None else self.box + 0.15 * (t - self.box)
        mx, my, z = self.box
        px = lambda p: (n[0] / 2 + (p[0] - mx) * z, n[1] / 2 - (p[1] - my) * z)
        img = np.where(m.odds > 0.5, 40, np.where(m.odds < 0, 255, 214)).astype(np.uint8)
        img = np.where((getattr(m, "low", m.odds * 0) > 1) & (img > 100), 120, img).T[::-1]
        s = 1 / z / S.CELL
        im = (
            Image.fromarray(img)
            .transform(
                n,
                Image.AFFINE,
                (
                    s,
                    0,
                    (mx - S.X0) / S.CELL - n[0] / 2 * s,
                    0,
                    s,
                    S.NY - (my - S.Y0) / S.CELL - n[1] / 2 * s,
                ),
                fillcolor=214,
            )
            .convert("RGB")
        )
        D = ImageDraw.Draw(im)
        if len(m.path) > 1:
            D.line([px(p) for p in m.path], fill=ORANGE, width=3)
        for o in g.known():
            x, y = px(o["at"])
            c = hexa(o["colour"])
            D.ellipse((x - 7, y - 7, x + 7, y + 7), fill=c, outline="white", width=2)
            D.text((x + 9, y - 8), o["kind"], font=font(12, "-Bold"), fill=INK)
        for o in getattr(m, "movers", []):
            if o["n"] > 2:
                x, y = px(o["at"])
                u, v = px(o["at"] + o["v"])
                D.ellipse((x - 8, y - 8, x + 8, y + 8), outline="#d8472f", width=3)
                D.line((x, y, u, v), fill="#d8472f", width=3)
        x, y = px(m.pose)
        a = m.pose[2]
        D.polygon(
            [
                (x + r * np.cos(a + t), y - r * np.sin(a + t))
                for r, t in ((14, 0), (11, 2.5), (11, -2.5))
            ],
            fill=BLUE,
        )
        return im

    def hold(self, seconds):
        [self.w.append_data(self.last) for _ in range(int(25 * seconds))]

    def close(self):
        self.w.close()


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    from robodog.vision.detector import load
    from robodog.vision.rooms import Rooms

    what, out, *a = sys.argv[1:]
    net, R = load(), Rooms(10)
    if what == "find":
        from robodog.vision.find_object import search
        from robodog.vision.house import house

        colour, kind = a[0].split()
        seed = (
            int(a[1])
            if len(a) > 1
            else next(s for s in range(999) if (kind, colour) in [t[:2] for t in house(s)[1]])
        )
        F = Film(out, R, title=f"Find the {a[0]}")
        print(search(kind, colour, seed, net, R, watch=F)[0])
    else:
        from robodog.vision.follow import follow

        F = Film(out, R, title="Follow the person in red")
        say = lambda g: (
            setattr(
                g,
                "said",
                "Following the person in red"
                if getattr(g, "since", 9) < 6
                else "Where did they go?",
            ),
            F(g),
        )
        print(follow(int(a[0]) if a else 8000, net, R, 45, watch=say)[0])
    F.hold(1.5)
    F.close()
