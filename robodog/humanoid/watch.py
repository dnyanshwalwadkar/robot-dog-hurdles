"""Video of the humanoid doing what it learned.   python -m robodog.humanoid.watch out.mp4

The body panels are downloaded from MuJoCo Menagerie the first time (38 MB). Physics runs on the
light model in assets/unitree_g1, the panels are only for looks."""

import os
import subprocess
import sys

import imageio
import mujoco
import numpy as np

from robodog.core.shot import Shot
from robodog.humanoid.learn import Humanoid

STORE = os.path.expanduser("~/.cache/robodog/menagerie")


def body():
    if not os.path.exists(f"{STORE}/unitree_g1/g1.xml"):
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/google-deepmind/mujoco_menagerie",
                STORE,
            ],
            check=True,
        )
        subprocess.run(["git", "-C", STORE, "sparse-checkout", "set", "unitree_g1"], check=True)
    s = mujoco.MjSpec.from_file(f"{STORE}/unitree_g1/g1.xml")
    s.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.78, 0.86, 0.94],
        rgb2=[0.95, 0.96, 0.97],
        width=256,
        height=1536,
    )
    s.add_texture(
        name="tiles",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.80, 0.83, 0.85],
        rgb2=[0.72, 0.76, 0.78],
        width=300,
        height=300,
    )
    q = s.add_material(name="tiles", texrepeat=[1, 1], texuniform=True)
    q.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="tiles")
    s.worldbody.add_light(
        pos=[1, -2, 5],
        dir=[-0.25, 0.4, -0.9],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.75, 0.75, 0.75],
        castshadow=True,
    )
    s.visual.headlight.ambient[:] = 0.35
    s.visual.headlight.diffuse[:] = 0.35
    return s.compile()


if __name__ == "__main__":
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    b = PPO.load(sys.argv[2] if len(sys.argv) > 2 else "trained/humanoid/g1.zip", device="cpu")
    m = body()
    d = mujoco.MjData(m)
    w = imageio.get_writer(sys.argv[1], fps=25, quality=8, macro_block_size=8)
    say = dict(walk="Walking", sidestep="Side-step dance", groove="Groove")
    for name, plan, seconds in (
        ("walk", "Only copying the plan: it falls", 3),
        ("walk", "Learned", 7),
        ("sidestep", "Learned", 7),
        ("groove", "Learned", 7),
    ):
        e = Humanoid(1, 3, 60, 0.0, (name,), 0.0)
        o = e.reset()
        S = Shot(w, m, far=2.9, tilt=-12, turn=130 if name == "walk" else 180, speed=1)
        S.spin = 0 if name == "walk" else 0.15
        for t in range(int(seconds * 50)):
            a = np.zeros((1, 29)) if "Only" in plan else b.predict(o, deterministic=True)[0]
            lying = "Only" in plan
            if lying:
                ref = e.now("q", 0.02)
                u = np.repeat(ref[:, None], 5, 1)
                e.state[:] = e.ro.rollout(e.m, e.data, e.state, u)[0][:, -1]
                e.steps += 1
            else:
                o = e.step(a)[0]
            d.qpos[:] = e.qpos[0]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            S(d, (d.qpos[0], d.qpos[1], 0.7), say[name], plan)
            if d.qpos[2] < 0.42:
                S.hold(0.8)
                break  # down. Only the feet can touch the floor in the light model, so stop here
        S.ren.close()
        e.close()
    w.close()
