"""Walking without AI: a classic model-predictive controller (MPC), to compare with the trained
brain.

  python -m robodog.control.mpc compare        both controllers on the same tests

It treats the robot as one heavy box pushed around by its feet. 50 times a second it asks: which
foot forces, over the next third of a second,
keep the box upright and at the right speed? That is a small optimisation problem with an exact
answer (a quadratic program). Feet in the air
swing to where they will be needed. Everything comes from physics, nothing is learned. The method
follows Di Carlo et al., 2018 (MIT Cheetah 3)."""

import json
import time

import mujoco
import numpy as np
import osqp
from scipy import sparse

from robodog.core.robot import HOME, LEGS, build_model
from robodog.core.senses import quat_rotmat
from robodog.core.single import Brain, SingleDog

N, DT = 12, 0.03  # looks 12 steps of 30 ms ahead
PERIOD, STANCE = 0.44, 0.58  # one stride, and the share of it each foot is on the ground
PHASE = np.array([0, 0.5, 0.5, 0])
HEIGHT, MU = 0.27, 0.5
Q = np.array([25, 25, 10, 2, 2, 60, 0.3, 0.3, 0.3, 2.0, 2.0, 0.4, 0])
# what matters: level, heading, position, height, turning speed, speed. And a small price on force
RF = 4e-5
skew = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class MPC:
    def __init__(self, m):
        self.m = m
        self.feet = [m.geom(x).id for x in LEGS]
        self.calf = [m.geom_bodyid[f] for f in self.feet]
        self.hip = [m.body(x + "_hip").id for x in LEGS]
        d = mujoco.MjData(m)
        d.qpos[2] = HEIGHT
        d.qpos[3] = 1
        d.qpos[7:19] = HOME
        mujoco.mj_forward(m, d)
        self.mass = m.body_subtreemass[1]
        I = np.zeros((3, 3))
        c = d.subtree_com[1].copy()
        for b in range(1, m.nbody):
            if m.body_rootid[b] != 1:
                continue
            R = d.ximat[b].reshape(3, 3)
            r = d.xipos[b] - c
            I += R @ np.diag(m.body_inertia[b]) @ R.T + m.body_mass[b] * (
                r @ r * np.eye(3) - np.outer(r, r)
            )
        self.I = I
        self.side = np.array([d.geom_xpos[f][:2] - c[:2] for f in self.feet])
        self.t = 0.0
        self.lift = np.zeros((4, 3))
        self.was = np.ones(4, bool)
        self.f = np.zeros((4, 3))
        self.k = 0
        self.goal = None
        self.solver = None
        self.ms = []

    def torque(self, d, cmd):
        """Joint torques for this physics step. cmd: forward, sideways, turning speed"""
        m = self.m
        R = quat_rotmat(d.qpos[None, 3:7])[0]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        com = d.subtree_com[1].copy()
        v = d.qvel[:3].copy()
        vw = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1], 0])
        P = np.array([d.geom_xpos[f] for f in self.feet])
        ph = (self.t / PERIOD + PHASE) % 1
        stance = ph < STANCE
        still = np.abs(cmd).sum() < 0.05 and np.hypot(*v[:2]) < 0.15
        if still:
            stance[:] = True
        if self.goal is None:
            self.goal = np.r_[com[:2], yaw]
        self.goal[:2] += vw[:2] * m.opt.timestep
        self.goal[2] += cmd[2] * m.opt.timestep
        e = self.goal[:2] - com[:2]
        self.goal[:2] = com[:2] + np.clip(e, -0.1, 0.1)
        self.goal[2] = yaw + np.clip(
            np.arctan2(np.sin(self.goal[2] - yaw), np.cos(self.goal[2] - yaw)), -0.3, 0.3
        )
        if self.k % 5 == 0:
            t0 = time.perf_counter()
            self.f = self.solve(d, com, v, R, yaw, P, cmd, vw, still)
            self.ms.append(1e3 * (time.perf_counter() - t0))
        self.k += 1
        self.t += m.opt.timestep
        tau = np.zeros(12)
        for i in range(4):
            J = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, J, None, P[i], self.calf[i])
            J = J[:, 6 + 3 * i : 9 + 3 * i]
            if stance[i]:
                tau[3 * i : 3 * i + 3] = -J.T @ self.f[i]
            else:
                if self.was[i]:
                    self.lift[i] = P[i]
                u = (ph[i] - STANCE) / (1 - STANCE)
                T = STANCE * PERIOD
                w = cmd[2]
                o = self.side[i]
                o = np.array([c * o[0] - s * o[1], s * o[0] + c * o[1]])
                o = o + w * T / 2 * np.array(
                    [-o[1], o[0]]
                )  # land where the foot will be under its hip halfway through the next step
                land = (
                    com[:2]
                    + o
                    + v[:2] * (T / 2 + (1 - u) * (1 - STANCE) * PERIOD)
                    + 0.16 * (v[:2] - vw[:2])
                )
                a = u * u * (3 - 2 * u)
                goal = np.r_[
                    self.lift[i][:2] * (1 - a) + land * a, 0.022 + 0.075 * np.sin(np.pi * u)
                ]
                vf = np.zeros(3)
                vf = (
                    J @ d.qvel[6 + 3 * i : 9 + 3 * i]
                    + v
                    + np.cross(R @ d.qvel[3:6], P[i] - d.xpos[1])
                )
                force = np.array([700, 700, 900.0]) * (goal - P[i]) - np.array([18, 18, 18.0]) * (
                    vf - np.r_[v[:2], 0]
                )
                tau[3 * i : 3 * i + 3] = J.T @ force + d.qfrc_bias[6 + 3 * i : 9 + 3 * i]
            self.was[i] = stance[i]
        return tau - 0.3 * d.qvel[6:18]

    def solve(self, d, com, v, R, yaw, P, cmd, vw, still):
        roll, pitch = np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1))
        x = np.r_[roll, pitch, yaw, com, R @ d.qvel[3:6], v, -9.81]
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        Iw = np.linalg.inv(Rz @ self.I @ Rz.T)
        A = np.eye(13)
        A[:3, 6:9] = Rz.T * DT
        A[3:6, 9:12] = np.eye(3) * DT
        A[11, 12] = DT
        ref = np.zeros((N, 13))
        ref[:, 12] = -9.81
        k = np.arange(1, N + 1)
        ref[:, 2] = self.goal[2] + cmd[2] * DT * k
        ref[:, 3:5] = self.goal[:2] + vw[:2] * DT * k[:, None]
        ref[:, 5] = HEIGHT
        ref[:, 8] = cmd[2]
        ref[:, 9:12] = vw
        on = (
            np.array([((self.t + (j + 0.5) * DT) / PERIOD + PHASE) % 1 < STANCE for j in range(N)])
            | still
        )
        Phi, G, At = np.zeros((13 * N, 13)), np.zeros((13 * N, 12 * N)), np.eye(13)
        Bs = []
        for j in range(N):
            B = np.zeros((13, 12))
            shift = vw * DT * j
            for i in range(4):
                r = P[i] - com - shift * 0
                B[6:9, 3 * i : 3 * i + 3] = Iw @ skew(r) * DT
                B[9:12, 3 * i : 3 * i + 3] = np.eye(3) * DT / self.mass
            Bs.append(B)
            At = A @ At
            Phi[13 * j : 13 * j + 13] = At
        pw = [np.eye(13)]
        [pw.append(A @ pw[-1]) for _ in range(N)]
        for j in range(N):
            for l in range(j + 1):
                G[13 * j : 13 * j + 13, 12 * l : 12 * l + 12] = pw[j - l] @ Bs[l]
        W = np.tile(Q, N)
        H = 2 * (G.T * W @ G + RF * np.eye(12 * N))
        g = 2 * G.T @ (W * (Phi @ x - ref.ravel()))
        rows = np.array([[1, 0, MU], [-1, 0, MU], [0, 1, MU], [0, -1, MU], [0, 0, 1.0]])
        C = sparse.kron(sparse.eye(4 * N), rows, format="csc")
        up = on.ravel()
        lo = np.zeros(20 * N)
        hi = np.where(np.repeat(up, 5), 1e6, 0.0)
        hi[4::5] = np.where(up, 160.0, 0.0)
        q = osqp.OSQP()
        q.setup(
            sparse.triu(sparse.csc_matrix(H), format="csc"),
            g,
            C,
            lo,
            hi,
            verbose=False,
            eps_abs=1e-3,
            eps_rel=1e-3,
            max_iter=400,
            warm_starting=True,
        )
        r = q.solve()
        f = r.x[:12].reshape(4, 3) if r.x is not None and np.isfinite(r.x).all() else self.f
        return f * on[0][:, None]


def torque_robot(extra_kg=0.0, grip=None):
    """The same robot, but its motors take torques directly."""
    m = build_model()
    m.actuator_gainprm[:, 0] = 1
    m.actuator_biasprm[:] = 0
    heavier(m, extra_kg, grip)
    return m


def heavier(m, kg, grip=None):
    k = (m.body_mass[1] + kg) / m.body_mass[1]
    m.body_mass[1] *= k
    m.body_inertia[1] *= k
    mujoco.mj_setConst(m, mujoco.MjData(m))
    if grip is not None:
        m.geom_friction[[m.geom(x).id for x in LEGS], 0] = grip


class Classic:
    """The MPC on its own robot, with the same interface as SingleDog."""

    def __init__(self, extra_kg=0.0, grip=None, seed=0):
        self.m = torque_robot(extra_kg, grip)
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:7] = 0, 0, 0.29, 1, 0, 0, 0
        self.d.qpos[7:19] = HOME
        mujoco.mj_forward(self.m, self.d)
        plain = torque_robot()
        self.c = MPC(plain)
        self.c.m = self.m
        self.cmd = np.zeros(3)
        self.want = np.zeros(3)  # it believes the robot has its normal weight

    order, fallen, speed, pose = SingleDog.order, SingleDog.fallen, SingleDog.speed, SingleDog.pose

    def step(self):
        self.cmd += np.clip(self.want - self.cmd, (-0.05, -0.03, -0.1), (0.05, 0.03, 0.1))
        for _ in range(5):
            self.d.ctrl[:] = self.c.torque(self.d, self.cmd)
            mujoco.mj_step(self.m, self.d)


class Learned(SingleDog):
    def __init__(self, extra_kg=0.0, grip=None, seed=0):
        m = build_model()
        heavier(m, extra_kg, grip)
        super().__init__(model=m, seed=seed)


def run(make, cmd, seconds=8.0, push=None, **k):
    """-> stayed up?, average speed error, energy per metre and kilo (cost of transport)"""
    g = make(**k)
    g.order(0, 0, 0)
    [g.step() for _ in range(25)]
    g.order(*cmd)
    err, E = [], 0.0
    for t in range(int(seconds * 50)):
        if push and t == 150:
            a = g.pose[2]
            g.d.qvel[:2] += [
                np.cos(a) * push[0] - np.sin(a) * push[1],
                np.sin(a) * push[0] + np.cos(a) * push[1],
            ]
        g.step()
        d = g.d
        bad = g.fallen or d.qpos[2] < 0.12
        if bad:
            return False, None, None
        if t > 75:
            err.append(g.speed() - cmd)
            E += np.maximum(d.actuator_force[:12] * d.qvel[6:18], 0).sum() * 0.02
    dist = np.hypot(*(np.array(cmd[:2]))) * (seconds - 1.5)
    return (
        True,
        float(np.abs(np.mean(err, 0) if False else np.array(err).mean(0)).max()),
        float(E / max(dist, 0.1) / 9.81 / g.m.body_subtreemass[1]),
    )


def limit(make, f, values):
    """The hardest value of a test it still survives."""
    best = None
    for v in values:
        if f(make, v):
            best = v
        else:
            break
    return best


if __name__ == "__main__":
    out = {}
    for name, make in (("Classic (MPC)", Classic), ("Learned (steer brain)", Learned)):
        r = {}
        ok, err, cot = run(make, (0.6, 0, 0))
        r["follows 0.6 m/s forward, error"] = err
        r["energy per metre and kilo at 0.6 m/s"] = cot
        r["follows sideways 0.25 m/s, error"] = run(make, (0, 0.25, 0))[1]
        r["follows a turn of 1 rad/s, error"] = run(make, (0.3, 0, 1.0))[1]
        r["fastest walk, m/s"] = limit(
            make,
            lambda m, v: (lambda q: q[0] and q[1] < 0.3)(run(m, (v, 0, 0), 6)),
            np.arange(0.4, 2.6, 0.2),
        )
        r["hardest push from the side, m/s"] = limit(
            make,
            lambda m, v: (
                run(m, (0.4, 0, 0), 7, push=(0, v))[0] and run(m, (0.4, 0, 0), 7, push=(0, -v))[0]
            ),
            np.arange(0.5, 4.1, 0.25),
        )
        r["heaviest surprise load, kg"] = limit(
            make, lambda m, v: run(m, (0.5, 0, 0), 6, extra_kg=v)[0], np.arange(1, 16.0)
        )
        r["lowest grip"] = limit(
            make,
            lambda m, v: run(m, (0.5, 0, 0), 6, grip=v)[0],
            [0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05],
        )
        g = make()
        g.order(0.6, 0, 0)
        t = time.perf_counter()
        [g.step() for _ in range(200)]
        full = (time.perf_counter() - t) / 200 * 1e3
        r["thinking time per decision, ms"] = (
            float(np.mean(g.c.ms)) if name.startswith("Classic") else None
        )
        if r["thinking time per decision, ms"] is None:
            b, x = Brain(), np.zeros(105)
            t = time.perf_counter()
            [b(x) for _ in range(500)]
            r["thinking time per decision, ms"] = (time.perf_counter() - t) * 2
        out[name] = {k: None if v is None else round(float(v), 3) for k, v in r.items()}
        print(name, json.dumps(out[name], indent=1), flush=True)
    import os

    os.makedirs("trained/control", exist_ok=True)
    json.dump(out, open("trained/control/mpc_vs_learned.json", "w"), indent=1)
