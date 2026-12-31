"""Nine skills at the same time, all from the same network.

python -m robodog.skills.watch_all out.mp4"""

import sys

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from robodog.core.shot import font
from robodog.skills.all_in_one import NAMES, dress, load
from robodog.skills.watch_skill import Show

GRID = (
    ("steer", "Steer"),
    ("run", "Run"),
    ("gaps", "Leap 80 cm gaps"),
    ("slopes", "Climb slopes"),
    ("getup", "Get up"),
    ("stand", "Stand up"),
    ("dance", "Dance"),
    ("crawl", "Crawl"),
    ("backflip", "Backflip"),
)
W, H = 424, 238

if __name__ == "__main__":
    torch.set_num_threads(1)
    net = load()
    w = imageio.get_writer(sys.argv[1], fps=25, quality=8, macro_block_size=8)
    cells = []
    for name, title in GRID:

        def start(name=name, seed=1):
            s = Show(name, seed=seed)
            i = NAMES.index({"stand": "tricks", "dance": "tricks"}.get(name, name))

            def act(o):
                with torch.no_grad():
                    return net(torch.from_numpy(dress(o, i))).numpy()

            s.b = act
            s.ren = mujoco.Renderer(s.vis, H, W)
            s.cam = mujoco.MjvCamera()
            s.cam.distance, s.cam.azimuth, s.cam.elevation = s.dist * 0.95, s.az, s.el
            s.at = np.array([s.d.qpos[0], s.d.qpos[1], 0.25])
            s.wait = 0
            return s

        cells.append([start, start(), title, 1])
    for t in range(500):
        im = Image.new("RGB", (1280, 720), "#1b2733")
        D = ImageDraw.Draw(im)
        for k, c in enumerate(cells):
            s = c[1]
            if s.wait or s.step() or s.k > s.seconds * 50:
                s.wait += 1
            if s.wait > 25:
                s.ren.close()
                c[3] += 1
                c[1] = s = c[0](seed=c[3])
            if t % 2:
                continue
            s.at += 0.15 * (
                np.array([s.d.qpos[0], s.d.qpos[1], 0.25 + 0.6 * max(0, s.d.qpos[2] - 0.35)]) - s.at
            )
            s.cam.lookat[:] = s.at
            s.ren.update_scene(s.d, s.cam)
            x, y = 2 + (k % 3) * 426, 2 + (k // 3) * 240
            im.paste(Image.fromarray(s.ren.render()), (x, y))
            f = font(14, "-Bold")
            D.rounded_rectangle(
                (x + 8, y + 8, x + 22 + D.textlength(c[2], font=f), y + 32), 6, fill="#1b2733"
            )
            D.text((x + 15, y + 11), c[2], font=f, fill="white")
        if t % 2 == 0:
            w.append_data(np.asarray(im))
    w.close()
