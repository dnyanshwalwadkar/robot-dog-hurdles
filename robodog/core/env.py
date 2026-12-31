"""Many robot dogs simulated at once, as a Stable-Baselines3 vectorised environment."""
import mujoco
import numpy as np
from gymnasium import spaces
from mujoco import rollout
from stable_baselines3.common.vec_env import VecEnv

from robodog.core import courses
from robodog.core.robot import HOME, KP, KD, SIM_DT, SUBSTEPS, build_model

CTRL_DT = SIM_DT * SUBSTEPS
SPEED = 0.7                                   # target walking speed, m/s
GAIT_HZ = 2.0                                 # steps per second for each leg
PHASE = np.array([0, .5, .5, 0])              # trot: diagonal legs move together
ACTION_SCALE = np.tile([.2, .45, .45], 4)     # policy output -> joint angle offset (rad)
SCAN_X, SCAN_Y = np.meshgrid(np.linspace(-.45, .9, 16), [-.15, 0, .15], indexing="ij")
SCAN_X, SCAN_Y = SCAN_X.ravel(), SCAN_Y.ravel()
N_OBS = 3 + 3 + 3 + 2 + 12 + 12 + 12 + 2 + len(SCAN_X)


def quat_rotmat(q):
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def make_obs(qpos, qvel, last_action, t, packed):
    """Everything the robot can sense. This is the ONLY input to the neural network."""
    R = quat_rotmat(qpos[:, 3:7])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    px = qpos[:, :1] + c * SCAN_X - s * SCAN_Y
    py = qpos[:, 1:2] + s * SCAN_X + c * SCAN_Y
    scan = qpos[:, 2:3] - .30 - courses.height_at(packed, px, py)       # terrain height around the body
    ph = 2 * np.pi * GAIT_HZ * t
    return np.concatenate([
        np.einsum("nji,nj->ni", R, qvel[:, :3]) * 2,     # body velocity
        qvel[:, 3:6] * .25,                              # rotation rate (gyro)
        R[:, 2, :],                                      # which way is up
        np.stack([yaw, np.clip(qpos[:, 1], -1, 1)], -1) * 2,  # heading and position across the lane
        qpos[:, 7:] - HOME, qvel[:, 6:] * .05,           # joint angles and speeds
        last_action,
        np.stack([np.sin(ph), np.cos(ph)], -1),          # rhythm clock
        np.clip(scan, -1, 1) * 5], -1).astype(np.float32)


class DogEnv(VecEnv):
    """kinds: course type per robot. level: fixed difficulty, or None for the automatic curriculum."""

    def __init__(self, n=256, kinds=("flat", "hurdles", "blocks", "stairs"), level=None, seed=0,
                 nthread=2, max_seconds=14., noise=True):
        super().__init__(n, spaces.Box(-np.inf, np.inf, (N_OBS,), np.float32),
                         spaces.Box(-5, 5, (12,), np.float32))
        self.rng = np.random.default_rng(seed)
        base = build_model()
        self.models = [base] + [base.__copy__() for _ in range(n - 1)]
        self.first = base.geom("obs0").id
        self.kinds = [kinds[i % len(kinds)] for i in range(n)]
        self.fixed, self.noise = level, noise
        self.level = np.full(n, 0.05 if level is None else level)
        self.datas = [mujoco.MjData(base) for _ in range(nthread)]
        self.pool = rollout.Rollout(nthread=nthread)
        self.nq, self.nv = base.nq, base.nv
        ns = mujoco.mj_stateSize(base, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((n, ns))
        self.packed = np.zeros((n, courses.N_BOXES, 5)); self.finish = np.zeros(n)
        self.act = np.zeros((n, 12)); self.prev_act = np.zeros((n, 12))
        self.max_steps = int(max_seconds / CTRL_DT)
        self.steps = np.zeros(n, int); self.clock0 = np.zeros(n)
        self.ret = np.zeros(n); self.stats = []
        self.replay_min = .3                     # after mastering 100%, restart at a random height above this

    # --- views into the packed simulator state: [time, qpos, qvel, ...]
    @property
    def qpos(self): return self.state[:, 1:1 + self.nq]
    @property
    def qvel(self): return self.state[:, 1 + self.nq:1 + self.nq + self.nv]
    @property
    def t(self): return self.clock0 + self.steps * CTRL_DT

    def _obs(self): return make_obs(self.qpos, self.qvel, self.act, self.t, self.packed)

    def _reset_one(self, i):
        boxes, self.finish[i] = courses.make_course(self.kinds[i], self.level[i], self.rng)
        self.packed[i] = courses.pack(boxes)
        courses.apply_to_model(self.models[i], boxes, self.first)
        k, r = float(self.noise), self.rng
        self.state[i] = 0
        yaw = r.uniform(-.25, .25) * k
        q = self.state[i, 1:1 + self.nq]
        q[:7] = [0, r.uniform(-.2, .2) * k, .29, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        q[7:] = HOME + r.uniform(-.1, .1, 12) * k
        self.qvel[i, :2] = r.uniform(-.3, .3, 2) * k
        self.act[i] = self.prev_act[i] = 0
        self.steps[i] = 0; self.ret[i] = 0
        self.clock0[i] = r.uniform(0, 1 / GAIT_HZ) * k

    def reset(self):
        for i in range(self.num_envs): self._reset_one(i)
        return self._obs()

    def step_async(self, a): self._a = np.clip(a, -5, 5).astype(float)

    def step_wait(self):
        self.prev_act, self.act = self.act, self._a
        target = HOME + ACTION_SCALE * self.act
        ctrl = np.repeat(target[:, None], SUBSTEPS, 1)
        st, sens = self.pool.rollout(self.models, self.datas, self.state, ctrl)
        self.state = st[:, -1].copy()
        self.steps += 1
        rew, fell, terms = self._reward(sens[:, -1])
        self._shove()
        self.ret += rew
        won = self.qpos[:, 0] > self.finish
        timeout = self.steps >= self.max_steps
        done = fell | won | timeout
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            infos[i] = {"terminal_observation": obs[i].copy(), "TimeLimit.truncated": bool(not fell[i]),
                        "episode": {"r": self.ret[i], "l": int(self.steps[i]), "t": 0}}
            frac = np.clip(self.qpos[i, 0] / self.finish[i], 0, 1)
            self.stats.append((self.kinds[i], self.level[i], bool(won[i]), bool(fell[i]), frac, self.steps[i]))
            if self.fixed is None:                       # curriculum: finish -> harder, fail early -> easier
                if won[i]: self.level[i] = self.level[i] + .05 if self.level[i] < .999 else self.rng.uniform(self.replay_min, 1)
                elif frac < .5: self.level[i] -= .05
                self.level[i] = np.clip(self.level[i], .05, 1)
            self._reset_one(i)
        if done.any(): obs = self._obs()
        return obs, rew.astype(np.float32), done, infos

    def _shove(self):
        """Random shoves make it robust. push_test.py and train_push.py replace this with stronger ones."""
        if self.noise:
            k = self.rng.random(self.num_envs) < CTRL_DT / 4
            self.qvel[k, :2] += self.rng.uniform(-.5, .5, (k.sum(), 2))

    def _reward(self, s):
        """What we WANT, written as numbers. Changing this changes how the robot walks."""
        n = self.num_envs
        fpos, fvel = s[:, :12].reshape(n, 4, 3), s[:, 12:24].reshape(n, 4, 3)
        foot, shin, belly, tau = s[:, 24:28], s[:, 28:32], s[:, 32], s[:, 33:45]
        q, v = self.qpos, self.qvel
        R = quat_rotmat(q[:, 3:7]); up = R[:, 2, 2]
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        contact = foot > 1
        ph = (GAIT_HZ * self.t[:, None] + PHASE) % 1
        swing = ph < .5
        ground = np.maximum(courses.height_at(self.packed, fpos[..., 0], fpos[..., 1]),
                            courses.height_at(self.packed, fpos[..., 0] + .08, fpos[..., 1]))
        lift = np.clip(fpos[..., 2] - .022 - ground, 0, .07) / .07
        t = {
            "walk at target speed": 2.0 * np.exp(-(v[:, 0] - SPEED) ** 2 / .1),
            "make progress":        1.0 * np.clip(v[:, 0], -1, SPEED),
            "stay in lane":         0.5 * np.exp(-(q[:, 1] ** 2) / .1) + 0.5 * np.exp(-yaw ** 2 / .1),
            "keep trot rhythm":     0.6 * ((contact != swing).mean(1)),
            "lift feet":            0.6 * (lift * swing * np.sin(2 * np.pi * ph).clip(0)).sum(1),
            "don't bounce":        -0.6 * v[:, 2] ** 2,
            "don't wobble":        -0.05 * (v[:, 3:5] ** 2).sum(1) - 0.05 * v[:, 5] ** 2,
            "stay level":          -1.0 * R[:, 2, 1] ** 2 - 0.4 * R[:, 2, 0] ** 2,
            "smooth actions":      -0.012 * ((self.act - self.prev_act) ** 2).sum(1),
            "save energy":         -2e-4 * (tau ** 2).sum(1),
            "natural pose":        -0.04 * ((q[:, 7:] - HOME) ** 2 * np.tile([4, 1, .5], 4)).sum(1),
            "no foot sliding":     -0.1 * ((fvel[..., :2] ** 2).sum(-1).clip(0, 4) * contact).sum(1),
            "no shin bumps":       -0.3 * (shin > 1).sum(1),
        }
        fell = (up < .4) | (belly > 1) | ~np.isfinite(q).all(1)
        r = sum(t.values()) * CTRL_DT - 1.0 * fell
        return np.nan_to_num(r), fell, t

    # --- boilerplate required by VecEnv
    def close(self): self.pool.close()
    def get_attr(self, name, indices=None): return [getattr(self, name, None)] * self.num_envs
    def set_attr(self, name, value, indices=None): setattr(self, name, value)
    def env_method(self, *a, indices=None, **k): raise NotImplementedError
    def env_is_wrapped(self, w, indices=None): return [False] * self.num_envs
