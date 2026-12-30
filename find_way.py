"""Skill 10: find the way to a target. A small "navigator" brain looks around and gives orders to the steering brain.

  python find_way.py train        about 10 minutes: practises on a simple dot-robot, no physics
  python find_way.py test         runs the navigator on the real walking robot in full physics
"""
import sys, time
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
from robot import N_BOXES
from skills import Steer

RAYS, SEE, NOBS = 24, 3.0, 24 + 3 + 3 + 3
ANG = np.linspace(-np.pi, np.pi, RAYS, endpoint=False)
LO, HI = np.array([-.2, -.3, -1.1]), np.array([.9, .3, 1.1])          # forward, sideways, turning
BODY, REACH = .30, .45                                                  # safety radius, how close counts as arrived


def arena(r, n=16):
    """Target 6 to 8 m away with pillars and short walls in between. -> boxes (N,4): x, y, half sizes; target"""
    goal = np.array([r.uniform(6, 8), r.uniform(-1.5, 1.5)]); B = np.full((N_BOXES, 4), 0.); B[:, 0] = -100
    k = 0
    while k < n:
        w = r.uniform(.12, .25), (r.uniform(.5, .9) if r.random() < .35 else r.uniform(.12, .25))
        c = np.array([r.uniform(1., goal[0] - .3), r.uniform(-2.6, 2.6)])
        if np.hypot(*(np.maximum(np.abs(goal - c) - w, 0))) < .7: continue
        B[k] = *c, *w; k += 1
    return B, goal


def look(B, x, y, yaw):
    """Distance to the nearest thing in 24 directions, like a simple laser scanner. B: (E,N,4)"""
    a = yaw[:, None] + ANG; d = np.stack([np.cos(a), np.sin(a)], -1)[:, :, None]; d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    o = np.stack([x, y], -1)[:, None, None]; t1 = (B[:, None, :, :2] - B[:, None, :, 2:] - o) / d; t2 = (B[:, None, :, :2] + B[:, None, :, 2:] - o) / d
    near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    return np.minimum(np.where((far > np.maximum(near, 0)), np.maximum(near, 0), SEE).min(-1), SEE)


def senses(B, goal, x, y, yaw, vel, last):
    g = goal - np.stack([x, y], -1); dist = np.hypot(*g.T); a = np.arctan2(g[:, 1], g[:, 0]) - yaw
    return np.concatenate([look(B, x, y, yaw) / SEE, np.stack([np.minimum(dist, 5) / 5, np.cos(a), np.sin(a)], -1), vel, last], -1).astype(np.float32)


def order(a): return LO + (np.clip(a, -1, 1) + 1) / 2 * (HI - LO)
def clear(B, x, y): return np.hypot(*np.moveaxis(np.maximum(np.abs(np.stack([x, y], -1)[:, None] - B[..., :2]) - B[..., 2:], 0), -1, 0)).min(-1)


class DotRobot(VecEnv):
    """A point that follows orders late and imprecisely, as the walking robot does. Thousands of times faster than physics."""
    def __init__(self, n=512, seed=0):
        super().__init__(n, spaces.Box(-np.inf, np.inf, (NOBS,), np.float32), spaces.Box(-1, 1, (3,), np.float32))
        self.r = np.random.default_rng(seed); self.B, self.goal = np.zeros((n, N_BOXES, 4)), np.zeros((n, 2))
        self.p, self.v, self.a, self.k, self.ret, self.wins = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, int), np.zeros(n), []
    def one(self, i): self.B[i], self.goal[i] = arena(self.r, self.r.integers(4, 18)); self.p[i] = 0, 0, self.r.uniform(-1, 1); self.v[i] = self.a[i] = 0; self.k[i] = 0; self.ret[i] = 0
    def obs(self): return senses(self.B, self.goal, *self.p.T, self.v, self.a)
    def reset(self): [self.one(i) for i in range(self.num_envs)]; return self.obs()
    def step_async(self, a): self.A = np.clip(a, -1, 1)
    def step_wait(self):
        old = np.hypot(*(self.goal - self.p[:, :2]).T); da = ((self.A - self.a) ** 2).sum(1); self.a = self.A.copy(); hit = np.zeros(self.num_envs, bool)
        for _ in range(4):                                              # 5 decisions per second
            self.v += .2 * (order(self.A) - self.v) + self.r.normal(size=self.v.shape) * .04
            c, s = np.cos(self.p[:, 2]), np.sin(self.p[:, 2])
            self.p += .05 * np.stack([c * self.v[:, 0] - s * self.v[:, 1], s * self.v[:, 0] + c * self.v[:, 1], self.v[:, 2]], -1)
            hit |= clear(self.B, *self.p[:, :2].T) < BODY
        dist = np.hypot(*(self.goal - self.p[:, :2]).T); won = dist < REACH; self.k += 1; late = self.k >= 150; near = clear(self.B, *self.p[:, :2].T)
        rew = 1.0 * (old - dist) - .02 - .02 * da - .15 * np.clip(.45 - near, 0, 1) - 3.0 * hit + 4.0 * won; self.ret += rew; done = hit | won | late
        o = self.obs(); info = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            info[i] = {"terminal_observation": o[i].copy(), "TimeLimit.truncated": bool(late[i] and not hit[i] and not won[i]), "episode": {"r": self.ret[i], "l": int(self.k[i]), "t": 0}}
            self.wins.append(bool(won[i])); self.one(i)
        return (self.obs() if done.any() else o), rew.astype(np.float32), done, info
    def close(self): pass
    def get_attr(self, n, indices=None): return [getattr(self, n, None)] * self.num_envs
    def set_attr(self, *a, **k): pass
    def env_method(self, *a, **k): pass
    def env_is_wrapped(self, *a, **k): return [False] * self.num_envs


class FindWay(Steer):
    """The real walking robot in an arena. Give it steering orders with order_all()."""
    auto = False; seconds = 40.; kinds_ = ("arena",)
    def setup(self): n = self.num_envs; self.B, self.goal = np.zeros((n, N_BOXES, 4)), np.zeros((n, 2)); self.last = np.zeros((n, 3)); self.pillars = 16
    def course(self, i):
        self.B[i], self.goal[i] = arena(self.rng, self.pillars); self.last[i] = 0
        return [(b[0], b[1], b[2], b[3], .45, "pillar") for b in self.B[i] if b[0] > -50], 1e9
    def on_reset(self, i): self.command(i, np.zeros(3))
    def _obs(self):
        keep, self.packed = self.packed, np.zeros_like(self.packed); self.packed[..., 0] = -100     # the steering brain only knows flat ground
        o = super()._obs(); self.packed = keep; return o
    def navigate(self, nav):
        p, v = self.qpos, self.qvel; w, x, y, z = p[:, 3:7].T; yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); c, s = np.cos(yaw), np.sin(yaw)
        vel = np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 5]], -1)
        self.last = np.clip(nav.predict(senses(self.B, self.goal, p[:, 0], p[:, 1], yaw, vel, self.last), deterministic=True)[0], -1, 1)
        for i, o in enumerate(order(self.last)): self.command(i, o)
    def score(self, p):
        r, o, f = super().score(p); there = np.hypot(*(self.goal - p.q[:, :2]).T) < REACH; self.finish[there] = -1e9
        return r, o, f


if __name__ == "__main__":
    if sys.argv[1] == "train":
        torch.set_num_threads(2); torch.manual_seed(0); e = DotRobot()
        m = PPO("MlpPolicy", e, device="cpu", n_steps=32, batch_size=2048, n_epochs=5, learning_rate=lambda l: 1e-4 + 5e-4 * l, gamma=.985, ent_coef=.003, target_kl=.03,
                policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.ELU, log_std_init=-.5))
        t = time.time(); out = sys.argv[2] if len(sys.argv) > 2 else "my_navigator"
        for k in range(20):
            m.learn(250_000, reset_num_timesteps=False); print(f"{m.num_timesteps/1e6:.1f}M {time.time()-t:.0f}s reached the target {100*np.mean(e.wins[-1000:]):.0f}%", flush=True); m.save(out)
    else:
        nav = PPO.load(sys.argv[2] if len(sys.argv) > 2 else "trained/skills/navigator.zip", device="cpu"); legs = PPO.load(sys.argv[3] if len(sys.argv) > 3 else "trained/skills/steer.zip", device="cpu")
        for pillars in (6, 11, 16):
            e = FindWay(100, level=1., seed=777); e.pillars = pillars; o = e.reset(); first = {}; k = 0
            while len(first) < 100:
                if k % 10 == 0: e.navigate(nav); o = e._obs()
                o, _, d, _ = e.step(legs.predict(o, deterministic=True)[0]); k += 1
                for i, s in zip(np.flatnonzero(d), e.stats[-d.sum():] if d.any() else []): first.setdefault(i, s)
            s = list(first.values()); print(f"{pillars} obstacles: reached {sum(x[2] for x in s)}/100, crashed or fell {sum(x[3] for x in s)}, average {np.mean([x[5] for x in s if x[2]] or [0])*.02:.1f} s", flush=True)
