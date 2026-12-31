"""The movements the humanoid is asked to learn: a walk, a side-step dance and an arm-swinging
groove, all designed here on paper.

Feet, hips and hands get simple paths, and the joint angles that reach them are solved for (inverse
kinematics). These are wishes, not physics: played back on the
motors, the robot falls over. Learning to do them without falling is the job of learn.py.

  python -m robodog.humanoid.moves"""

import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
XML, FILE = (
    os.path.join(HERE, "assets/unitree_g1/g1.xml"),
    os.path.join(HERE, "trained/humanoid/moves.npz"),
)
NAMES = ("walk", "sidestep", "groove")
BEAT = 0.56  # seconds per beat of the dances (107 beats a minute)
FEET, HANDS, SHOULDERS = (
    ("left_ankle_roll_link", "right_ankle_roll_link"),
    ("left_wrist_yaw_link", "right_wrist_yaw_link"),
    ("left_shoulder_pitch_link", "right_shoulder_pitch_link"),
)
ease = lambda u: u * u * (3 - 2 * u)


def wish(name, t):
    """Where the body parts should be at time t. -> hips (x, y, z), heading, feet (x, y, z) twice,
    hands from the shoulders twice, period, which foot stands"""
    if name == "walk":
        T, v = 0.84, 0.7
        stand = 0.6
        ph = (t / T + np.array([0, 0.5])) % 1
        feet = np.zeros((2, 3))
        down = ph < stand
        for i in range(2):
            y = 0.105 * (1 - 2 * i)
            u = (ph[i] - stand) / (1 - stand)
            a, b = v * T * stand / 2, -v * T * stand / 2
            feet[i] = (
                (v * t + a - v * T * ph[i], y, 0)
                if down[i]
                else (v * t + b + (a - b) * ease(u), y, 0.085 * np.sin(np.pi * u))
            )
        s = np.sin(2 * np.pi * t / T)
        hands = np.array(
            [
                (0.10 - 0.13 * np.sin(2 * np.pi * (t / T + 0.1)), 0.07, -0.36),
                (0.10 + 0.13 * np.sin(2 * np.pi * (t / T + 0.1)), 0.07, -0.36),
            ]
        )
        return (
            np.array(
                [
                    v * t + 0.02,
                    0.035 * np.sin(2 * np.pi * (t / T - 0.05)),
                    -0.03 + 0.012 * np.cos(4 * np.pi * (t / T - 0.05)),
                ]
            ),
            0.0,
            feet,
            hands,
            T,
            down,
        )
    b = t / BEAT
    i = int(b) % 4
    u = b % 1
    if name == "sidestep":  # step left, together, step right, together, arms up on the wide step
        T = 4 * BEAT
        W = 0.18
        y = {0: ((0, 1), (0, 0)), 1: ((1, 1), (0, 1)), 2: ((1, 1), (1, 0)), 3: ((1, 0), (0, 0))}[i]
        k = ease(np.clip((u - 0.15) / 0.7, 0, 1))
        up = 0.07 * np.sin(np.pi * np.clip((u - 0.15) / 0.7, 0, 1))
        feet = np.array(
            [
                (0, 0.12 + W * (y[0][0] + (y[0][1] - y[0][0]) * k), up * (y[0][0] != y[0][1])),
                (0, -0.12 + W * (y[1][0] + (y[1][1] - y[1][0]) * k), up * (y[1][0] != y[1][1])),
            ]
        )
        g = 0.5 - 0.5 * np.cos(np.pi * b)
        hips = np.array(
            [
                0.0,
                W * (0.5 - 0.5 * np.cos(np.pi * (b - 0.15) / 2 * 1.0)),
                -0.05 - 0.02 * np.cos(2 * np.pi * b),
            ]
        )
        hips[1] = W * (0.5 - 0.5 * np.cos(np.pi * (b + 0.1) / 2))
        hands = np.array(
            [(0.16, 0.12 + 0.16 * g, -0.22 + 0.32 * g), (0.16, 0.12 + 0.16 * g, -0.22 + 0.32 * g)]
        )
        return hips, 0.0, feet, hands, T, feet[:, 2] < 0.004
    T = 4 * BEAT
    s = np.sin(np.pi * b)
    feet = np.array([(0, 0.14, 0), (0, -0.14, 0)], float)
    p = (1 + np.sin(np.pi * b)) / 2
    q = 1 - p  # groove: hips sway, body turns, one hand up and then the other
    lift = 0.05 * max(0, np.sin(np.pi * b)) ** 2
    low = 0.05 * max(0, -np.sin(np.pi * b)) ** 2
    feet[0, 2], feet[1, 2] = 0 * lift, 0 * low
    return (
        np.array([0.0, 0.07 * s, -0.05 - 0.025 * np.cos(2 * np.pi * b)]),
        0.28 * np.sin(np.pi * b),
        feet,
        np.array([(0.18, 0.16, -0.20 + 0.38 * p), (0.18, 0.16, -0.20 + 0.38 * q)]),
        T,
        np.ones(2, bool),
    )


def solve(name, hz=50):
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    q = m.key("knees_bent").qpos.copy()
    rest = q.copy()
    F, H, S = ([m.body(n).id for n in g] for g in (FEET, HANDS, SHOULDERS))
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    R0 = [d.xmat[f].reshape(3, 3).copy() for f in F]
    soles = min(
        d.geom_xpos[m.geom(g).id][2] - m.geom_size[m.geom(g).id][-1]
        for g in ("left_foot", "right_foot")
    )
    z0 = np.mean([d.xpos[f][2] for f in F]) - soles
    base = q[2] - soles
    T = wish(name, 0)[4]
    n = round(T * hz)
    out = []
    limits = m.jnt_range[1:]
    palm = np.array([0.08, 0, 0])
    for k in range(-2 * n, n + 1):
        t = k / hz
        hips, yaw, feet, hands, _, down = wish(name, t + 2 * T)
        hips = hips.copy()
        shift = wish(name, 2 * T)[0][0] if name == "walk" else 0.0
        hips[0] -= shift
        feet = feet - (shift, 0, 0)
        q[:3] = hips + (0, 0, base)
        q[3:7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        for _ in range(12):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J, e = [], []
            for i in (0, 1):
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jp, jr, F[i])
                J += [10 * jp, 4 * jr]
                D = R0[i] @ d.xmat[F[i]].reshape(3, 3).T
                e += [
                    10 * (feet[i] + (0, 0, z0) - d.xpos[F[i]]),
                    2 * np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]),
                ]
                c, s = np.cos(yaw), np.sin(yaw)
                h = hands[i] * (1, 1 - 2 * i, 1)
                g = d.xpos[S[i]] + (c * h[0] - s * h[1], s * h[0] + c * h[1], h[2])
                x = d.xpos[H[i]] + d.xmat[H[i]].reshape(3, 3) @ palm
                jp = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp, None, x, H[i])
                J.append(2 * jp)
                e.append(2 * (g - x))
            J = np.vstack(J)[:, 6:]
            dq = np.linalg.solve(
                J.T @ J + 0.03 * np.eye(29), J.T @ np.concatenate(e) + 0.02 * (rest[7:] - q[7:])
            )
            q[7:] = np.clip(q[7:] + np.clip(dq, -0.2, 0.2), limits[:, 0], limits[:, 1])
        if k >= 0:
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            out.append((q.copy(), [d.xpos[f].copy() for f in F], down))
    Q = np.array([o[0] for o in out])
    feet = np.array([o[1] for o in out])
    down = np.array([o[2] for o in out], float)
    speed = (Q[-1, :2] - Q[0, :2]) / T
    yaw = 2 * np.arctan2(Q[:, 6], Q[:, 3])
    cyc = lambda x: (np.roll(x[:-1], -1, 0) - np.roll(x[:-1], 1, 0)) * hz / 2
    v = np.gradient(Q[:, :2], 1 / hz, axis=0)[:-1]
    miss = np.abs(np.array([wish(name, k / hz)[2] + (0, 0, z0) for k in range(n + 1)]) - feet).max()
    print(
        f"{name}: {T:.2f} s, {speed[0]:.2f} m/s, feet reach their wishes within {100 * miss:.1f} cm, fastest joint {np.abs(cyc(Q[:, 7:])).max():.1f} rad/s"
    )
    return dict(
        T=T,
        q=Q[:-1, 7:],
        qd=cyc(Q[:, 7:]),
        z=Q[:-1, 2],
        y=Q[:-1, 1],
        yaw=yaw[:-1],
        w=cyc(yaw),
        v=v,
        down=down[:-1],
        feet=feet[:-1] - Q[:-1, None, :3] * (1, 1, 0),
    )


if __name__ == "__main__":
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    np.savez_compressed(
        FILE, **{f"{n}_{k}": np.asarray(v, np.float32) for n in NAMES for k, v in solve(n).items()}
    )
