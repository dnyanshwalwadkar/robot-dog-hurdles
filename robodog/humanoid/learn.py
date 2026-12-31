"""A humanoid (Unitree G1, 29 motors) learns to walk and dance in full physics. One brain for three
movements.

  python -m robodog.humanoid.learn train [out.zip] [steps] [start from]
      20 million decisions, about an hour on two processor cores
  python -m robodog.humanoid.learn test [brain]

It sees its joints, tilt and speed, and the movement it should be making right now (from moves.py).
It answers with small corrections to those joint angles,
50 times a second. Points for matching the movement, for staying upright and for being gentle with
the motors. Falling ends the attempt."""

import json
import sys
import time

import mujoco
import numpy as np
from gymnasium import spaces
from mujoco import rollout
from stable_baselines3.common.vec_env import VecEnv

from robodog.core.senses import quat_rotmat
from robodog.humanoid.moves import FILE, NAMES, XML

DT, SUB, SCALE = 0.02, 5, 0.35


class Humanoid(VecEnv):
    def __init__(self, n=256, seed=0, seconds=10.0, push=0.4, moves=NAMES, rough=1.0):
        self.m = m = mujoco.MjModel.from_xml_path(XML)
        m.opt.timestep = DT / SUB
        m.vis.global_.offwidth = 1280
        self.rng = np.random.default_rng(seed)
        self.limit = int(seconds / DT)
        self.push = push
        self.rough = rough
        z = np.load(FILE)
        self.ref = {
            k: [z[f"{c}_{k}"] for c in NAMES]
            for k in ("T", "q", "qd", "z", "y", "yaw", "w", "v", "down", "feet")
        }
        super().__init__(
            n, spaces.Box(-np.inf, np.inf, (137,), np.float32), spaces.Box(-1, 1, (29,), np.float32)
        )
        self.C = np.array([NAMES.index(moves[i % len(moves)]) for i in range(n)])
        self.nstate = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((n, self.nstate))
        self.qpos, self.qvel = self.state[:, 1:37], self.state[:, 37:72]
        self.ro = rollout.Rollout(nthread=2)
        self.data = [mujoco.MjData(m) for _ in range(2)]
        self.act = np.zeros((n, 29))
        self.steps = np.zeros(n, int)
        self.p0 = np.zeros(n)
        self.ret = np.zeros(n)
        self.stats = []
        self.heading = np.zeros(n)
        self.tau = m.jnt_actfrcrange[1:, 1]
        self.kp = m.actuator_gainprm[:, 0]
        self.rest = m.key("knees_bent").qpos[7:]
        self.I = np.arange(n)
        [self._one(i) for i in range(n)]

    def now(self, k, ahead=0.0):
        """The reference at this moment, for every robot."""
        first = self.ref[k][0]
        out = np.zeros((self.num_envs, *first.shape[1:]))
        for c in range(len(NAMES)):
            i = np.flatnonzero(self.C == c)
            R = self.ref[k][c]
            p = ((self.p0[i] + (self.steps[i] * DT + ahead) / self.ref["T"][c]) % 1) * len(R)
            a = p.astype(int) % len(R)
            f = (p % 1).reshape(-1, *[1] * (R.ndim - 1))
            out[i] = (1 - f) * R[a] + f * R[(a + 1) % len(R)]
        return out

    def _one(self, i):
        r = self.rng
        self.p0[i] = r.random()
        c = self.C[i]
        self.steps[i] = 0
        k = int(self.p0[i] * len(self.ref["q"][c]))
        g = lambda n: self.ref[n][c][k]
        yaw = g("yaw")
        q = self.qpos[i]
        q[:] = 0
        q[1] = g("y")
        q[2] = g("z") + 0.005
        q[3], q[6] = np.cos(yaw / 2), np.sin(yaw / 2)
        q[7:] = g("q") + r.normal(0, 0.02, 29)
        v = self.qvel[i]
        v[:] = 0
        v[:2] = g("v")
        v[5] = g("w")
        v[6:] = g("qd")
        self.act[i] = 0
        self.ret[i] = 0
        self.state[i, 72:] = 0

    def _obs(self):
        q, v = self.qpos, self.qvel
        R = quat_rotmat(q[:, 3:7])
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        e = yaw - self.now("yaw")
        self.off = np.arctan2(np.sin(e), np.cos(e))
        lin = np.einsum("nji,nj->ni", R, v[:, :3])
        ref = self.now("q", DT)
        p = 2 * np.pi * ((self.p0 + self.steps * DT / np.array(self.ref["T"])[self.C]) % 1)
        self.R = R
        r, s = self.rng, 0.5 * self.rough
        one = np.zeros((self.num_envs, 3))
        one[self.I, self.C] = 1
        c, n = np.cos(yaw), np.sin(yaw)
        w = self.now("v")
        self.vel = np.stack([c * v[:, 0] + n * v[:, 1], c * v[:, 1] - n * v[:, 0]], -1)
        return np.concatenate(
            [
                R[:, 2],
                0.25 * v[:, 3:6] + s * r.normal(0, 0.05, (len(q), 3)),
                lin + s * r.normal(0, 0.1, (len(q), 3)),
                ref - self.rest,
                q[:, 7:] - ref + s * r.normal(0, 0.02, ref.shape),
                0.05 * v[:, 6:] + s * r.normal(0, 0.02, ref.shape),
                self.act,
                np.stack([np.sin(p), np.cos(p), self.off], -1),
                w,
                self.now("w")[:, None],
                self.now("down"),
                (q[:, 2] - self.now("z"))[:, None],
                one,
            ],
            -1,
        ).astype(np.float32)

    def reset(self):
        [self._one(i) for i in range(self.num_envs)]
        return self._obs()

    def step_async(self, a):
        self.a = np.clip(a, -3, 3)

    def step_wait(self):
        ref = self.now("q", DT)
        target = ref + SCALE * self.a
        u = np.repeat(target[:, None], SUB, 1)
        S, _ = self.ro.rollout(self.m, self.data, self.state, u)
        self.state[:] = S[:, -1]
        self.steps += 1
        q, v = self.qpos, self.qvel
        bad = ~np.isfinite(self.state).all(1)
        self.state[bad] = 0
        q[bad, 3] = 1
        k = self.rng.random(self.num_envs) < DT / 3.0
        v[k, :2] += self.rng.normal(0, self.push, (k.sum(), 2))
        o = self._obs()
        j = ((q[:, 7:] - self.now("q")) ** 2 * self.W).sum(1)
        dv = ((self.vel - self.now("v")) ** 2).sum(1)
        up = self.R[:, 2, 2]
        dz = q[:, 2] - self.now("z")
        da = ((self.a - self.act) ** 2).sum(1)
        r = DT * (
            1.0
            + 2.0 * np.exp(-1.0 * j)
            + 1.5 * np.exp(-5 * dv)
            + 0.6 * np.exp(-1.0 * (v[:, 5] - self.now("w")) ** 2)
            + 0.8 * np.exp(-60 * dz**2)
            + 1.0 * np.exp(-12 * (1 - up) * 2)
            + 0.5 * np.exp(-4 * self.off**2)
            - 0.012 * da
            - 0.004 * (self.a**2).sum(1)
            - 2e-5 * ((self.kp * (target - q[:, 7:])).clip(-self.tau, self.tau) ** 2).sum(1)
            - 0.05 * (v[:, 3:5] ** 2).sum(1).clip(0, 20)
        )
        self.act = self.a.copy()
        fell = bad | (up < 0.6) | (q[:, 2] < self.now("z") - 0.22)
        done = fell | (self.steps >= self.limit)
        r = np.nan_to_num(r) - 1.0 * fell
        self.ret += r
        info = [{} for _ in range(self.num_envs)]
        self.err = np.stack([np.sqrt(j / 29), np.sqrt(dv)], -1)
        if done.any():
            for i in np.flatnonzero(done):
                info[i] = dict(
                    terminal_observation=o[i],
                    episode=dict(r=self.ret[i], l=int(self.steps[i])),
                    **{"TimeLimit.truncated": not fell[i]},
                )
                self.stats.append((NAMES[self.C[i]], self.steps[i] * DT, not fell[i]))
                self._one(i)
            o = self._obs()
        return o, r.astype(np.float32), done, info

    W = np.r_[np.ones(12), 1, 1, 1, np.full(14, 0.5)]

    def close(self):
        self.ro.close()

    def get_attr(self, n, indices=None):
        return [getattr(self, n, None)] * self.num_envs

    def set_attr(self, *a, **k):
        pass

    def env_method(self, *a, **k):
        pass

    def env_is_wrapped(self, *a, **k):
        return [False] * self.num_envs


def test(act, n=60, seconds=20, push=0.4, seed=9):
    e = Humanoid(n, seed, seconds, push)
    o = e.reset()
    up = np.ones(n, bool)
    E = np.zeros((n, 2))
    c = np.zeros(n)
    go = np.zeros(n)
    for _ in range(int(seconds / DT)):
        o, _, d, _ = e.step(act(o))
        fell = d & (e.steps == 0) & (c < seconds / DT - 1)
        up &= ~fell
        E[up] += e.err[up]
        c[up] += 1
        go[up] += e.vel[up, 0]
    return {
        m: dict(
            stayed_up_20_s=round(100 * float(up[e.C == i].mean())),
            joint_error_degrees=round(
                float(np.degrees(E[e.C == i, 0].sum() / max(c[e.C == i].sum(), 1))), 1
            ),
            forward_speed=round(float(go[e.C == i].sum() / max(c[e.C == i].sum(), 1)), 2),
        )
        for i, m in enumerate(NAMES)
    }


if __name__ == "__main__":
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    out = sys.argv[2] if len(sys.argv) > 2 else None
    if sys.argv[1] == "train":
        torch.set_num_threads(2)
        torch.manual_seed(0)
        e = Humanoid(256)
        out = out or "my_humanoid.zip"
        N = int(float(sys.argv[3])) if len(sys.argv) > 3 else 20_000_000

        class Log(BaseCallback):
            t, k = time.time(), 0

            def _on_step(self):
                return True

            def _on_rollout_end(self):
                self.k += 1
                if self.k % 80 == 0:
                    s = e.stats[-400:]
                    print(
                        f"{self.num_timesteps / 1e6:5.2f}M {time.time() - self.t:5.0f}s std {self.model.policy.log_std.exp().mean().item():.2f} | "
                        + " ".join(
                            f"{m} {np.mean([x[1] for x in s if x[0] == m] or [0]):.1f}s {100 * np.mean([x[2] for x in s if x[0] == m] or [0]):.0f}%"
                            for m in NAMES
                        ),
                        flush=True,
                    )
                    self.model.save(out, exclude=["lr_schedule", "learning_rate"])

        rate = (
            (lambda f: 1e-4 + 5e-4 * f) if len(sys.argv) < 5 else (lambda f: 2e-5 + 8e-5 * f)
        )  # gently, if it already knows something: big steps made it forget how to stand
        m = PPO(
            "MlpPolicy",
            e,
            device="cpu",
            learning_rate=rate,
            n_steps=24,
            batch_size=1536,
            n_epochs=5,
            gamma=0.985,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.001,
            vf_coef=0.5,
            max_grad_norm=1.0,
            target_kl=0.02,
            policy_kwargs=dict(
                net_arch=dict(pi=[256, 128], vf=[256, 128]),
                activation_fn=torch.nn.ELU,
                log_std_init=-1.2,
            ),
        )
        if len(sys.argv) > 4:
            m.policy.load_state_dict(PPO.load(sys.argv[4], device="cpu").policy.state_dict())
            m.policy.log_std.data.fill_(-1.5)
            m.ent_coef = 0.0  # go on from an earlier brain, with less trial and error
        m.learn(N, callback=Log())
        m.save(out, exclude=["lr_schedule", "learning_rate"])
    else:
        torch.set_num_threads(1)
        b = PPO.load(out or "trained/humanoid/g1.zip", device="cpu")
        f = lambda o: b.predict(o, deterministic=True)[0]
        s = dict(
            learned=test(f, 150, push=0.0),
            gentle_shoves=test(f, 150, push=0.2),
            hard_shoves=test(f, 150, push=0.4),
            playback=test(lambda o: np.zeros((len(o), 29)), push=0.0),
        )
        print(json.dumps(s, indent=1))
        json.dump(s, open("trained/humanoid/results.json", "w"), indent=1)
