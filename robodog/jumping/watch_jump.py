"""Part 2: watch the robot jump.
python -m robodog.jumping.watch_jump --course boxes --height 0.4
    live 3D window (macOS: mjpython -m robodog.jumping.watch_jump ...)
python -m robodog.jumping.watch_jump --course walls --height 0.4 --video out.mp4
"""

import argparse
import time

import mujoco

from robodog.jumping import jump
from robodog.jumping.jump import MAX_BOX, MAX_WALL, MIN_H
from robodog.walk import watch


def runner(policy, course, height, seed):
    level = (height - MIN_H) / ((MAX_BOX if course == "boxes" else MAX_WALL) - MIN_H)
    return watch.Runner(policy, course, level, seed)


def camera(cam, x):
    cam.lookat[:] = [x + 0.25, 0, 0.38]
    cam.distance = 2.5
    cam.azimuth = 108
    cam.elevation = -12


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="trained/jump.zip")
    p.add_argument("--course", default="boxes", choices=jump.JUMP_KINDS)
    p.add_argument("--height", type=float, default=0.4, help="metres")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--video")
    a = p.parse_args()
    watch.camera = lambda cam, x, az=0: camera(cam, x)
    if a.video:
        import imageio

        w = imageio.get_writer(a.video, fps=25, quality=8, macro_block_size=8)
        for f in watch.frames(runner(a.policy, a.course, a.height, a.seed), 25):
            w.append_data(f)
        w.close()
    else:
        import mujoco.viewer

        while True:  # a new random course after every run
            run = runner(a.policy, a.course, a.height, a.seed)
            a.seed += 1
            with mujoco.viewer.launch_passive(run.m, run.d) as v:
                done = False
                while v.is_running() and not done:
                    t = time.time()
                    done = run.step()
                    camera(v.cam, run.d.qpos[0])
                    v.sync()
                    time.sleep(max(0, 0.02 - (time.time() - t)))
                if not done:
                    break
                time.sleep(1.5)
