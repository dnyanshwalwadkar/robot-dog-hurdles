"""Learn to move like a real dog.

  python -m robodog.imitation.dog_motion clips <folder>
      turn the motion-capture files into Go2 movements (already done: trained/mocap/dog.npz)
  python -m robodog.imitation.dog_motion train [out]          about 40 minutes
  python -m robodog.imitation.dog_motion test [brain]
  python -m robodog.imitation.dog_motion watch out.mp4

A real dog was filmed with markers on its body. Its pace, trot and spin were fitted to a robot by
the authors of "Learning Agile Robotic Locomotion Skills by
Imitating Animals" (Peng et al., 2020). Here those movements are scaled to the Go2. The recording
alone is not enough: played back on the motors, the robot falls.
So a brain learns to make the same movement while keeping its balance: points for matching the dog's
legs, feet, body and speed at every moment."""

import json
import os
import re
import sys

import numpy as np

from robodog.core.robot import HOME, LEGS
from robodog.core.senses import ACTION_SCALE, quat_rotmat
from robodog.skills.skills import SKILLS, Skill

FILE = "trained/mocap/dog.npz"
CLIPS = ("pace", "trot", "spin", "backwards")
K = 64  # every clip is one stride, cut into 64 moments


def clips(folder):
    """Robot in the files: a Laikago with 25 cm leg parts. Ours: 21.3 cm. Same joint angles,
    everything else 15% smaller."""
    import mujoco

    from robodog.core.robot import build_model

    m = build_model()
    d = mujoco.MjData(m)
    out = {}
    turn = np.array([-1, 1, 1, 1, 1, 1] * 2)
    zero = np.array([0, -0.6, 0.66] * 4)
    half = np.full(4, 0.5)
    for name, f in zip(CLIPS, ("dog_pace", "dog_trot", "dog_spin", "dog_backwards_trot")):
        a = json.loads(re.sub(r",\s*([\]}])", r"\1", open(os.path.join(folder, f + ".txt")).read()))
        F = np.array(a["Frames"])
        T = (len(F) - 1) * a["FrameDuration"]
        J = (F[:, 7:] * turn - zero).reshape(-1, 4, 3)[:, [1, 0, 3, 2]].reshape(-1, 12)
        wxyz = lambda q: q[..., [3, 0, 1, 2]]
        R = quat_rotmat(wxyz(F[:, 3:7])) @ quat_rotmat(half[None])[0].T
        yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
        net = yaw[-1] - yaw[0] if name == "spin" else 0.0
        yaw = yaw if name == "spin" else yaw * 0
        pos = F[:, :3] * 0.852
        s = np.linspace(0, len(F) - 1, K + 1)[:-1]
        at = lambda x: np.stack([np.interp(s, np.arange(len(F)), c) for c in x.T], -1)
        cyc = lambda x: (np.roll(x, -1, 0) - np.roll(x, 1, 0)) / (2 * T / K)
        q = at(J)
        tilt = at(np.stack([R[:, 2, 0], R[:, 2, 1]], -1))
        y = np.interp(s, np.arange(len(F)), yaw)
        w = np.gradient(y, T / K) if net else y * 0
        v = np.stack(
            [
                np.interp(s, np.arange(len(F)), np.gradient(pos[:, i], a["FrameDuration"]))
                for i in (0, 1)
            ],
            -1,
        )
        c, n = np.cos(y), np.sin(y)
        v = np.stack([c * v[:, 0] + n * v[:, 1], c * v[:, 1] - n * v[:, 0]], -1)
        z = np.interp(s, np.arange(len(F)), pos[:, 2])
        feet = np.zeros((K, 4, 3))
        for k in range(K):
            r = R[int(round(s[k]))]
            cy, sy = np.cos(-yaw[int(round(s[k]))]), np.sin(-yaw[int(round(s[k]))])
            r = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ r
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, r.ravel())
            d.qpos[:3] = 0, 0, z[k]
            d.qpos[3:7] = quat
            d.qpos[7:19] = q[k]
            mujoco.mj_kinematics(m, d)
            feet[k] = [d.geom_xpos[m.geom(l).id] for l in LEGS]
        low = feet[..., 2].min() - 0.022
        z -= low
        feet[..., 2] -= low
        print(
            name,
            f"{T:.2f} s a stride, {v[:, 0].mean():.2f} m/s, turning {w.mean():.2f} rad/s, body {z.mean():.2f} m high",
        )
        out |= {
            f"{name}_{k}": np.asarray(x, np.float32)
            for k, x in dict(T=T, q=q, qd=cyc(q), tilt=tilt, z=z, v=v, w=w, feet=feet).items()
        }
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    np.savez_compressed(FILE, **out)


class DogMotion(Skill):
    """x: which movement (4 numbers), and how far through the stride (2 numbers)."""

    lane = False
    seconds = 8.0
    kinds_ = CLIPS

    def setup(self):
        z = np.load(FILE)
        self.ref = {
            k: np.stack([z[f"{c}_{k}"] for c in CLIPS])
            for k in ("T", "q", "qd", "tilt", "z", "v", "w", "feet")
        }
        n = self.num_envs
        self.C = np.array([CLIPS.index(k) for k in self.kinds])
        self.p0 = np.zeros(n)
        self.sum = np.zeros((n, 4))
        self.log = []

    def phase(self):
        return (self.p0 + self.steps * 0.02 / self.ref["T"][self.C]) % 1

    def now(self, k, p=None):
        p = (self.phase() if p is None else p) * K
        i = p.astype(int) % K
        f = (p % 1).reshape(-1, *[1] * (self.ref[k].ndim - 2))
        return (1 - f) * self.ref[k][self.C, i] + f * self.ref[k][self.C, (i + 1) % K]

    def start(self, i, q, r, k):
        self.p0[i] = r.random()
        c = self.C[i]
        j = int(self.p0[i] * K) % K
        q[7:] = self.ref["q"][c, j] + r.normal(0, 0.03, 12)
        q[2] = self.ref["z"][c, j] + 0.01
        self.sum[i] = 0
        self.qvel[i, :2] = self.ref["v"][c, j]
        self.qvel[i, 5] = self.ref["w"][c, j]
        self.qvel[i, 6:] = self.ref["qd"][c, j]

    def _obs(self):
        p = 2 * np.pi * self.phase()
        self.x[:] = 0
        self.x[self.I, self.C] = 1
        self.x[:, 4], self.x[:, 5] = np.sin(p), np.cos(p)
        return super()._obs()

    def errors(self, p):
        c, s = np.cos(p.yaw)[:, None], np.sin(p.yaw)[:, None]
        f = p.fpos - p.q[:, None, :3]
        f = np.stack(
            [c * f[..., 0] + s * f[..., 1], c * f[..., 1] - s * f[..., 0], p.fpos[..., 2]], -1
        )
        return (
            ((p.q[:, 7:] - self.now("q")) ** 2).sum(1),
            ((f - self.now("feet")) ** 2).sum((1, 2)),
            (np.stack([p.vx, p.vy], -1) - self.now("v")),
            p.v[:, 5] - self.now("w"),
        )

    def score(self, p):
        j, f, v, w = self.errors(p)
        steady = np.exp(
            -60 * (p.q[:, 2] - self.now("z")) ** 2
            - 6 * ((p.R[:, 2, :2] - self.now("tilt")) ** 2).sum(1)
        )
        self.sum += np.stack([np.sqrt(j / 12), np.sqrt(f / 4), np.hypot(*v.T), np.abs(w)], -1)
        rate = (
            1.5 * np.exp(-1.2 * j)
            + 0.3 * np.exp(-0.004 * ((p.v[:, 6:] - self.now("qd")) ** 2).sum(1))
            + 1.2 * np.exp(-25 * f)
            + 0.7 * steady
            + 1.2 * np.exp(-4 * (v**2).sum(1))
            + 0.7 * np.exp(-0.6 * w**2)
            - 0.008 * p.dact
            - 1e-4 * (p.tau**2).sum(1)
        )
        return rate, 0, (p.up < 0.5) | p.belly


SKILLS["dog"] = (DogMotion, "trained/skills/steer.zip", 9, 0.4, 5e-4, 1.0, 0)


def test(act, n=48, seconds=8):
    """How close to the real dog? -> per movement: average joint, foot and speed error, and how
    often it stayed up"""
    e = DogMotion(n, level=1.0, seed=5, noise=True)
    o = e.reset()
    up = np.ones(n, bool)
    S = np.zeros((n, 4))
    c = np.zeros(n)
    go = np.zeros((n, 2))
    for t in range(int(seconds * 50) - 2):
        o, _, d, _ = e.step(act(o, e))
        up &= ~d
        k = up
        S[k] = e.sum[k]
        c[k] = e.steps[k]
        go[k] += np.stack([np.hypot(*e.qvel[k, :2].T), e.qvel[k, 5]], -1)
    out = {}
    for i, name in enumerate(CLIPS):
        k = e.C == i
        m = S[k].sum(0) / max(c[k].sum(), 1)
        out[name] = dict(
            stayed_up=round(100 * float(up[k].mean())),
            joint_error_degrees=round(float(np.degrees(m[0])), 1),
            foot_error_cm=round(100 * float(m[1]), 1),
            speed=round(float(go[k, 0].sum() / c[k].sum()), 2),
            dog_speed=round(float(np.hypot(*e.ref["v"][i].T).mean()), 2),
            turning=round(float(go[k, 1].sum() / c[k].sum()), 2),
            dog_turning=round(float(e.ref["w"][i].mean()), 2),
        )
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "clips":
        clips(sys.argv[2])
    else:
        import torch
        from stable_baselines3 import PPO

        if what == "train":
            from robodog.skills.train_skill import Log, new_policy

            out = sys.argv[2] if len(sys.argv) > 2 else "my_dog"
            torch.set_num_threads(2)
            torch.manual_seed(0)
            m = new_policy(
                DogMotion(256, level=1.0), SKILLS["dog"][1], 0.4, lambda left: 1e-4 + 4e-4 * left
            )
            m.learn(int(float(sys.argv[3]) if len(sys.argv) > 3 else 9e6), callback=Log(out))
            m.save(out, exclude=["lr_schedule", "learning_rate"])
        else:
            torch.set_num_threads(1)
            b = PPO.load(
                sys.argv[2] if what == "test" and len(sys.argv) > 2 else "trained/skills/dog.zip",
                device="cpu",
            )
            act = lambda o, e: b.predict(o, deterministic=True)[0]
            if what == "test":
                out = dict(
                    learned=test(act),
                    playback=test(
                        lambda o, e: (
                            (e.now("q", (e.phase() + 0.03 / e.ref["T"][e.C]) % 1) - HOME)
                            / ACTION_SCALE
                        )
                    ),
                )
                print(json.dumps(out, indent=1))
                json.dump(out, open("trained/skills/dog.json", "w"), indent=1)
            else:
                import imageio
                import mujoco

                from robodog.core.robot import build_model
                from robodog.core.shot import Shot

                m = build_model(visual=True)
                d, r = mujoco.MjData(m), mujoco.MjData(m)
                w = imageio.get_writer(sys.argv[2], fps=25, quality=8, macro_block_size=8)
                say = dict(pace="Pace", trot="Trot", spin="Spin", backwards="Trot backwards")
                for name in CLIPS:
                    e = DogMotion(1, level=1.0, seed=4, kinds=[name], noise=False)
                    o = e.reset()
                    S = Shot(w, m, far=2.3, tilt=-14, turn=100 if name != "spin" else 60)
                    x = np.zeros(3)
                    for t in range(200):
                        v, k = e.now("v")[0], e.now("w")[0]
                        c, n = np.cos(x[2]), np.sin(x[2])
                        x += 0.02 * np.array([c * v[0] - n * v[1], n * v[0] + c * v[1], k])
                        o = e.step(act(o, e))[0]
                        d.qpos[:] = e.qpos[0]
                        r.qpos[:] = e.qpos[0]
                        r.qpos[:2] = d.qpos[0] if name != "spin" else 0, 0.75
                        r.qpos[2] = e.now("z")[0]
                        a = x[2]
                        tilt = e.now("tilt")[0]
                        q1, q2 = (
                            np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]),
                            np.array([1, tilt[1] / 2, -tilt[0] / 2, 0]),
                        )
                        q = np.zeros(4)
                        mujoco.mju_mulQuat(q, q1, q2 / np.linalg.norm(q2))
                        r.qpos[3:7] = q
                        r.qpos[7:19] = e.now("q")[0]
                        for z in (d, r):
                            mujoco.mj_kinematics(m, z)
                            mujoco.mj_camlight(m, z)
                        S(
                            d,
                            (
                                (d.qpos[0] + (r.qpos[0] if name == "spin" else d.qpos[0])) / 2,
                                0.37 + 0.5 * d.qpos[1],
                                0.22,
                            ),
                            say[name],
                            "Front: the brain, in full physics. Behind: the real dog's movement, played back like a puppet",
                            r,
                        )
                    S.ren.close()
                w.close()
