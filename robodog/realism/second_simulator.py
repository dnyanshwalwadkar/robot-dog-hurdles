"""Does it still work in a different simulator? A brain can learn to exploit small errors in one
physics engine, so this rebuilds the robot in
Drake (https://drake.mit.edu), which computes contacts in a completely different way, and runs the
same brains on the same courses, without retraining.

  pip install drake
  python -m robodog.realism.second_simulator [--n 40] [--dir trained/robust] [--save FILE]

Three worlds: "mujoco" is where it learned. "drake" is the same robot in the other engine. "drake,
real motors" adds what real motors do:
less force at high speed, 10 ms of delay, and 15% less strength."""

import argparse
import json
import os

import numpy as np

from robodog.core.env import ACTION_SCALE, CTRL_DT, DogEnv, make_obs, quat_rotmat
from robodog.core.robot import HOME, KD, KP, build_model
from robodog.jumping.jump import JumpEnv

DT = 0.001


class DrakeDog:
    """One robot in Drake, built from the numbers in the MuJoCo model: same masses, joints, motors
    and collision shapes."""

    def __init__(self, boxes, grip=0.8, real_motors=False):
        from pydrake.common.eigen_geometry import Quaternion
        from pydrake.geometry import Box, Capsule, Cylinder, HalfSpace, Sphere
        from pydrake.math import RigidTransform, RotationMatrix
        from pydrake.multibody.math import SpatialForce  # noqa: F401  (loads the bindings)
        from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, CoulombFriction
        from pydrake.multibody.tree import RevoluteJoint, SpatialInertia, UnitInertia
        from pydrake.systems.analysis import Simulator
        from pydrake.systems.framework import DiagramBuilder

        m = build_model()
        b = DiagramBuilder()
        p, sg = AddMultibodyPlantSceneGraph(b, time_step=DT)
        self.real, self.p = real_motors, p
        bodies = {}
        pose = lambda pos, quat: RigidTransform(
            RotationMatrix(Quaternion(quat / np.linalg.norm(quat))), pos
        )
        mu = CoulombFriction(grip, grip)
        for i in range(1, m.nbody):
            name, k = m.body(i).name, m.body_mass[i]
            if k <= 0:
                continue
            R = RotationMatrix(
                Quaternion(m.body_iquat[i] / np.linalg.norm(m.body_iquat[i]))
            ).matrix()
            I = R @ np.diag(m.body_inertia[i]) @ R.T
            c = m.body_ipos[i]
            G = I / k + np.dot(c, c) * np.eye(3) - np.outer(c, c)
            bodies[i] = p.AddRigidBody(
                name,
                SpatialInertia(
                    k, c, UnitInertia(G[0, 0], G[1, 1], G[2, 2], G[0, 1], G[0, 2], G[1, 2])
                ),
            )
        self.act = []
        for j in range(1, m.njnt):
            i = m.jnt_bodyid[j]
            q = p.AddJoint(
                RevoluteJoint(
                    m.joint(j).name,
                    p.AddFrame(
                        _frame(
                            p,
                            bodies[m.body_parentid[i]],
                            pose(m.body_pos[i], m.body_quat[i]),
                            m.joint(j).name,
                        )
                    ),
                    bodies[i].body_frame(),
                    m.jnt_axis[j],
                    float(m.dof_damping[m.jnt_dofadr[j]]),
                )
            )
            q.set_position_limits([m.jnt_range[j][0]], [m.jnt_range[j][1]])
            a = p.AddJointActuator(m.joint(j).name, q)
            a.set_default_rotor_inertia(float(m.dof_armature[m.jnt_dofadr[j]]))
            a.set_default_gear_ratio(1.0)
            self.act.append(q)
        self.loss = m.dof_frictionloss[6:18].copy()
        lim = np.abs(m.actuator_forcerange[:, 1])
        self.lim = lim
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in bodies or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            s, t = m.geom_size[g], m.geom_type[g]
            shape = {
                2: lambda: Sphere(s[0]),
                3: lambda: Capsule(s[0], 2 * s[1]),
                5: lambda: Cylinder(s[0], 2 * s[1]),
                6: lambda: Box(*(2 * s)),
            }[int(t)]()
            p.RegisterCollisionGeometry(
                bodies[m.geom_bodyid[g]], pose(m.geom_pos[g], m.geom_quat[g]), shape, f"g{g}", mu
            )
        p.RegisterCollisionGeometry(
            p.world_body(),
            HalfSpace.MakePose(np.array([0, 0, 1.0]), np.zeros(3)),
            HalfSpace(),
            "ground",
            mu,
        )
        for k, (x, y, hx, hy, h, *_) in enumerate(boxes):
            p.RegisterCollisionGeometry(
                p.world_body(),
                RigidTransform([x, y, h / 2 - 0.1]),
                Box(2 * hx, 2 * hy, h + 0.2),
                f"box{k}",
                mu,
            )
        robot = [x for i in bodies.values() for x in p.GetCollisionGeometriesForBody(i)]
        from pydrake.geometry import CollisionFilterDeclaration, GeometrySet

        sg.collision_filter_manager().Apply(
            CollisionFilterDeclaration().ExcludeWithin(GeometrySet(robot))
        )  # robot parts don't touch each other, as in training
        p.Finalize()
        self.base = bodies[min(bodies)]
        d = b.Build()
        self.sim = Simulator(d)
        self.c = self.sim.get_mutable_context()
        self.pc = p.GetMyMutableContextFromRoot(self.c)
        self.port = p.get_actuation_input_port()
        self.t = 0.0
        self.iq = [q.position_start() for q in self.act]
        self.iv = [q.velocity_start() for q in self.act]
        self.belly_shapes = {x for x in p.GetCollisionGeometriesForBody(self.base)}

    def set(self, qpos, qvel):
        p, R = self.p, quat_rotmat(qpos[None, 3:7])[0]
        from pydrake.math import RigidTransform, RotationMatrix
        from pydrake.multibody.math import SpatialVelocity

        p.SetFreeBodyPose(self.pc, self.base, RigidTransform(RotationMatrix(R), qpos[:3]))
        p.SetFreeBodySpatialVelocity(self.pc, self.base, SpatialVelocity(R @ qvel[3:6], qvel[:3]))
        for k, j in enumerate(self.act):
            j.set_angle(self.pc, qpos[7 + k])
            j.set_angular_rate(self.pc, qvel[6 + k])
        self.sim.Initialize()
        self.held = [qpos[7:].copy()] * 10

    def get(self):
        """Position and speed in MuJoCo's layout."""
        p = self.p
        X = p.EvalBodyPoseInWorld(self.pc, self.base)
        V = p.EvalBodySpatialVelocityInWorld(self.pc, self.base)
        q, v = p.GetPositions(self.pc), p.GetVelocities(self.pc)
        R = X.rotation().matrix()
        return np.r_[X.translation(), X.rotation().ToQuaternion().wxyz(), q[self.iq]], np.r_[
            V.translational(), R.T @ V.rotational(), v[self.iv]
        ]

    def step(self, target):
        for _ in range(round(CTRL_DT / DT)):
            q, v = self.p.GetPositions(self.pc)[self.iq], self.p.GetVelocities(self.pc)[self.iv]
            self.held = [*self.held[1:], target]
            aim = self.held[0] if self.real else target
            lim = self.lim
            if self.real:
                lim = (
                    0.85
                    * self.lim
                    * np.clip(1.6 * (1 - np.abs(v) / np.where(self.lim > 30, 21.0, 32.0)), 0.05, 1)
                )  # force falls away near top speed
            tau = np.clip(KP * (aim - q) - KD * v, -lim, lim) - self.loss * np.tanh(v / 0.05)
            self.port.FixValue(self.pc, tau)
            self.t += DT
            self.sim.AdvanceTo(self.t)

    def belly(self):
        """The same rule as in training: more than 1 newton on the underside of the body."""
        r = self.p.get_contact_results_output_port().Eval(self.pc)
        i = self.base.index()
        X = self.p.EvalBodyPoseInWorld(self.pc, self.base).inverse()
        f = 0
        for k in range(r.num_point_pair_contacts()):
            c = r.point_pair_contact_info(k)
            if (
                i in (c.bodyA_index(), c.bodyB_index())
                and (np.abs(X.multiply(c.contact_point())) < (0.4, 0.12, 0.13)).all()
            ):
                f += np.linalg.norm(c.contact_force())
        return f > 1


def _frame(p, body, X, name):
    from pydrake.multibody.tree import FixedOffsetFrame

    return FixedOffsetFrame(name + "_parent", body, X)


def courses_for(cls, kind, level, n, seed):
    e = cls(n, kinds=[kind], level=level, seed=seed, noise=False)
    e.reset()
    return e


def in_drake(act, e, i, extra=None, real=False, seconds=20.0):
    """Run brain act on course i of environment e, in Drake. -> did it reach the finish without
    tipping over? (In training, touching the ground with the belly also ended a run. Here it may
    scrape and carry on.)"""
    packed = e.packed[i : i + 1]
    boxes = [b for b in packed[0] if b[0] > -50]
    d = DrakeDog(boxes, real_motors=real)
    q, v = e.qpos[i].copy(), e.qvel[i].copy()
    d.set(q, v)
    last = np.zeros(12)
    scrapes = 0
    for k in range(int(seconds / CTRL_DT)):
        o = make_obs(q[None], v[None], last[None], np.array([e.clock0[i] + k * CTRL_DT]), packed)
        if extra is not None:
            o = np.concatenate([o, extra], 1)
        last = np.clip(act(o.astype(np.float32))[0], -5, 5)
        d.step(HOME + ACTION_SCALE * last)
        q, v = d.get()
        up = quat_rotmat(q[None, 3:7])[0, 2, 2]
        scrapes += d.belly()
        if up < 0.3 or not np.isfinite(q).all():
            return False
        if q[0] > e.finish[i]:
            return True
    return False


def in_mujoco(act, e):
    o = e.reset()
    first = {}
    while len(first) < e.num_envs:
        o, _, d, _ = e.step(act(o))
        for i, s in zip(np.flatnonzero(d), e.stats[-int(d.sum()) :] if d.any() else []):
            first.setdefault(int(i), s)
    return [first[i][2] for i in range(e.num_envs)]


if __name__ == "__main__":
    import torch
    from stable_baselines3 import PPO

    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--save")
    p.add_argument("--dir", default="trained")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = {}
    load = lambda f: (lambda m: lambda o: m.predict(o, deterministic=True)[0])(
        PPO.load(f, device="cpu")
    )
    rows = [
        ("Walking, flat ground", DogEnv, "policy.zip", "flat", 1.0),
        ("Hurdles, 12 cm", DogEnv, "policy.zip", "hurdles", 0.75),
        ("Hurdles, 16 cm", DogEnv, "policy.zip", "hurdles", 1.0),
        ("Uneven blocks, 14 cm", DogEnv, "policy.zip", "blocks", 1.0),
        ("Stairs, 10 cm", DogEnv, "policy.zip", "stairs", 0.75),
        ("Stairs, 13 cm", DogEnv, "policy.zip", "stairs", 1.0),
        ("Jumping on boxes, 30 cm", JumpEnv, "jump.zip", "boxes", 0.5),
    ]
    for name, cls, f, kind, level in rows:
        if not os.path.exists(f"{a.dir}/{f}"):
            continue
        act = load(f"{a.dir}/{f}")
        r = {}
        r["mujoco"] = 100 * float(np.mean(in_mujoco(act, courses_for(cls, kind, level, 100, 99))))
        e = courses_for(cls, kind, level, a.n, 99)
        for w, real in (("drake", False), ("drake, real motors", True)):
            r[w] = 100 * float(np.mean([in_drake(act, e, i, real=real) for i in range(a.n)]))
        out[name] = r
        print(name, r, flush=True)
    if a.save:
        json.dump(out, open(a.save, "w"), indent=1)
