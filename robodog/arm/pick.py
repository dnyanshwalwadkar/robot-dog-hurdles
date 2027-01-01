"""An arm on its back: pick things up from the floor, carry them, put them in a box, and open a door
with a handle.

  python -m robodog.arm.pick test [n]
      pick up a cube and drop it in the box, then the door
  python -m robodog.arm.pick video out.mp4

The legs are a trained brain: the steering brain after extra practice with a weight wandering about
on its back (train_legs.py). The arm is classic robotics: work out the joint angles
that put the fingers at the right spot (inverse kinematics), again 50 times a second, so the fingers
stay steady while the body sways. Where the cube, the box
and the handle are is told to it within 1 cm. Finding things by camera is the job of
robodog.vision."""

import json
import os
import sys

import mujoco
import numpy as np

from robodog.core.robot import HERE, build_model
from robodog.core.single import Brain, SingleDog
from robodog.navigation.slam import wrap

LEGS = os.path.join(HERE, "trained/numpy/laden.npz")
G = mujoco.mjtGeom
A1, A2, TIP = 0.28, 0.27, 0.17
STOW = np.array([0, -1.9, 2.6, -0.3, 0.0])
GREY, DARK, ORANGE = (0.80, 0.82, 0.85, 1), (0.16, 0.18, 0.21, 1), (0.95, 0.45, 0.16, 1)


def world(door=False, visual=False, extra=None):
    def edit(s):
        b = s.body("base")
        hinge, slide = mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE

        def part(p, name, pos, geoms, axis=None, rng=None, kind=hinge, kp=120, force=25, arm=0.02):
            q = p.add_body(name=name, pos=pos)
            for t, size, at, quat, col, mass in geoms:
                q.add_geom(
                    type=t,
                    size=size,
                    pos=at,
                    quat=quat,
                    rgba=col,
                    mass=mass,
                    contype=0,
                    conaffinity=0,
                    group=1,
                )
            if axis:
                q.add_joint(
                    name=name,
                    type=kind,
                    axis=axis,
                    range=rng,
                    limited=True,
                    damping=1.2 if kind == hinge else 6,
                    armature=arm,
                )
                a = s.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
                a.set_to_position(kp=kp, kv=kp * 0.035)
                a.forcerange = [-force, force]
                a.forcelimited = True
            return q

        I, Y, X = [1, 0, 0, 0], [0.7071, 0.7071, 0, 0], [0.7071, 0, 0.7071, 0]
        p = part(
            b,
            "arm_turn",
            [0.12, 0, 0.07],
            [(G.mjGEOM_CYLINDER, [0.05, 0.03, 0], [0, 0, 0.02], I, DARK, 0.5)],
            [0, 0, 1],
            [-2.6, 2.6],
        )
        p = part(
            p,
            "arm_shoulder",
            [0, 0, 0.07],
            [
                (G.mjGEOM_CYLINDER, [0.036, 0.042, 0], [0, 0, 0], Y, ORANGE, 0.3),
                (G.mjGEOM_CAPSULE, [0.02, A1 / 2 - 0.02, 0], [A1 / 2, 0, 0], X, GREY, 0.3),
            ],
            [0, 1, 0],
            [-2.6, 1.6],
        )
        p = part(
            p,
            "arm_elbow",
            [A1, 0, 0],
            [
                (G.mjGEOM_CYLINDER, [0.03, 0.036, 0], [0, 0, 0], Y, ORANGE, 0.25),
                (G.mjGEOM_CAPSULE, [0.017, A2 / 2 - 0.02, 0], [A2 / 2, 0, 0], X, GREY, 0.22),
            ],
            [0, 1, 0],
            [-0.2, 2.8],
        )
        p = part(
            p,
            "arm_wrist",
            [A2, 0, 0],
            [(G.mjGEOM_CYLINDER, [0.024, 0.028, 0], [0, 0, 0], Y, ORANGE, 0.15)],
            [0, 1, 0],
            [-1.9, 2.2],
            kp=50,
            force=10,
            arm=0.008,
        )
        p = part(
            p,
            "arm_roll",
            [0.05, 0, 0],
            [(G.mjGEOM_BOX, [0.025, 0.045, 0.016], [0.02, 0, 0], I, DARK, 0.15)],
            [1, 0, 0],
            [-3, 3],
            kp=25,
            force=6,
            arm=0.004,
        )
        for n, y in (("finger_left", 1), ("finger_right", -1)):
            f = part(
                p,
                n,
                [0.05, y * 0.012, 0],
                [(G.mjGEOM_BOX, [0.035, 0.005, 0.012], [0.03, y * 0.005, 0], I, GREY, 0.03)],
                [0, y, 0],
                [0, 0.045],
                slide,
                kp=500,
                force=25,
                arm=0.01,
            )
            f.add_geom(
                name=n,
                type=G.mjGEOM_BOX,
                size=[0.022, 0.004, 0.013],
                pos=[0.055, 0, 0],
                rgba=DARK,
                mass=0.01,
                contype=2,
                conaffinity=2,
                friction=[1.4, 0.02, 0.001],
                condim=4,
                solref=[0.006, 1],
            )
        p.add_site(name="grip", pos=[0.05 + 0.055, 0, 0], size=[0.005] * 3)
        w = s.worldbody
        c = w.add_body(name="cube", pos=[2, 0, 0.025])
        c.add_freejoint(name="cube")
        c.add_geom(
            name="cube",
            type=G.mjGEOM_BOX,
            size=[0.024] * 3,
            rgba=[0.9, 0.15, 0.12, 1],
            mass=0.12,
            friction=[1.2, 0.02, 0.001],
            condim=4,
            contype=3,
            conaffinity=3,
        )
        t = w.add_body(name="bin", pos=[0, 0, -3], mocap=True)
        for x, y, a, b_ in (
            (0, 0.13, 0.14, 0.008),
            (0, -0.13, 0.14, 0.008),
            (0.13, 0, 0.008, 0.13),
            (-0.13, 0, 0.008, 0.13),
        ):
            t.add_geom(
                type=G.mjGEOM_BOX,
                size=[a, b_, 0.11],
                pos=[x, y, 0.11],
                rgba=[0.2, 0.45, 0.85, 1],
                contype=3,
                conaffinity=3,
            )
        t.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.13, 0.13, 0.005],
            pos=[0, 0, 0.005],
            rgba=[0.15, 0.35, 0.7, 1],
            contype=3,
            conaffinity=3,
        )
        if door:
            for y in (-0.98, 0.98):
                w.add_geom(
                    type=G.mjGEOM_BOX,
                    size=[0.04, 0.5, 0.6],
                    pos=[2.2, y, 0.6],
                    rgba=[0.80, 0.78, 0.73, 1],
                )
            k = w.add_body(name="door", pos=[2.2, -0.47, 0.6])
            k.add_joint(
                name="door",
                type=hinge,
                axis=[0, 0, 1],
                range=[-1.9, 0],
                limited=True,
                damping=1.2,
                frictionloss=0.6,
            )
            k.add_geom(
                name="door",
                type=G.mjGEOM_BOX,
                size=[0.02, 0.465, 0.59],
                pos=[0, 0.465, 0],
                rgba=[0.55, 0.36, 0.2, 1],
                mass=6,
                contype=3,
                conaffinity=3,
            )
            h = k.add_body(name="handle", pos=[-0.07, 0.84, -0.06])
            h.add_joint(
                name="handle",
                type=hinge,
                axis=[1, 0, 0],
                range=[0, 0.8],
                limited=True,
                stiffness=1.2,
                damping=0.08,
                springref=0,
            )
            h.add_geom(
                name="handle",
                type=G.mjGEOM_BOX,
                size=[0.012, 0.075, 0.012],
                pos=[0, -0.06, 0],
                rgba=[0.85, 0.85, 0.88, 1],
                mass=0.1,
                contype=2,
                conaffinity=2,
                friction=[1, 0.02, 0.001],
            )
            h.add_geom(
                type=G.mjGEOM_CYLINDER,
                size=[0.012, 0.035, 0],
                pos=[0.03, 0, 0],
                quat=X,
                rgba=[0.85, 0.85, 0.88, 1],
                mass=0.05,
                contype=0,
                conaffinity=0,
            )
            s.add_exclude(
                name="frame", bodyname1="world", bodyname2="door"
            )  # the door does not scrape its own frame
            e = s.add_equality(
                name="latch",
                type=mujoco.mjtEq.mjEQ_JOINT,
                objtype=mujoco.mjtObj.mjOBJ_JOINT,
                name1="door",
            )
            e.data[:5] = 0
            e.solref = [0.01, 1]

    return build_model(visual=visual, edit=lambda s: (edit(s), extra and extra(s)))


class ArmDog(SingleDog):
    def __init__(self, seed=0, door=False, visual=False, extra=None):
        super().__init__(
            model=world(door, visual, extra),
            seed=seed,
            brain=Brain(LEGS) if os.path.exists(LEGS) else None,
        )
        m = self.m
        self.J = [
            m.joint(n) for n in ("arm_turn", "arm_shoulder", "arm_elbow", "arm_wrist", "arm_roll")
        ]
        self.qa = np.array([j.qposadr[0] for j in self.J])
        self.va = np.array([j.dofadr[0] for j in self.J])
        self.ca = np.array([m.actuator(j.name).id for j in self.J])
        self.cf = [m.actuator(n).id for n in ("finger_left", "finger_right")]
        self.site = m.site("grip").id
        self.goal = STOW.copy()
        self.d.qpos[self.qa] = STOW
        self.hand = None
        self.open = 0.0
        self.w = mujoco.MjData(m)
        self.door = door
        self.lo, self.hi = m.jnt_range[[j.id for j in self.J]].T
        self.d.ctrl[self.ca] = STOW
        mujoco.mj_forward(m, self.d)
        self.said = ""

    def reach(self, target, point=np.array([0, 0, -1.0])):
        """Joint angles that bring the grip to target (world), with the fingers pointing along
        point. -> how far off it is now"""
        real = self.d.site_xpos[self.site]
        last = getattr(self, "aim", target)
        self.fix = (
            np.zeros(3)
            if np.linalg.norm(target - last) > 0.04 or not hasattr(self, "fix")
            else np.clip(self.fix + 0.06 * (target - real), -0.03, 0.03)
        )
        self.aim = target.copy()
        target = (
            target + self.fix
        )  # the arm sags a little under its own weight: aim that much higher
        m, w = self.m, self.w
        w.qpos[:] = self.d.qpos
        q = self.goal.copy()
        for _ in range(12):
            w.qpos[self.qa] = q
            mujoco.mj_kinematics(m, w)
            mujoco.mj_comPos(m, w)
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, w, jp, jr, self.site)
            R = w.site_xmat[self.site].reshape(3, 3)
            e = np.r_[target - w.site_xpos[self.site], 0.25 * np.cross(R[:, 0], point)]
            J = np.vstack([jp, 0.25 * jr])[:, self.va]
            q = np.clip(
                q + np.clip(J.T @ np.linalg.solve(J @ J.T + 2e-4 * np.eye(6), e), -0.25, 0.25),
                self.lo,
                self.hi,
            )
            q[4] *= 0.85
        self.goal = self.goal + np.clip(q - self.goal, -0.06, 0.06)
        return float(np.linalg.norm(real - self.aim))

    def stow(self):
        self.goal = self.goal + np.clip(STOW - self.goal, -0.04, 0.04)
        return float(np.abs(self.goal - STOW).max())

    def step(self):
        c = self.d.ctrl
        c[self.ca] = self.goal
        c[self.cf] = self.open
        super().step()
        if (
            self.door
            and self.d.eq_active[0]
            and self.d.qpos[self.m.joint("handle").qposadr[0]] > 0.45
        ):
            self.d.eq_active[0] = 0  # handle pressed: the latch lets go

    def face(self, x, y, a, tol=(0.04, 0.06)):
        """Walk to a spot and turn to a heading. -> True when there"""
        p = self.pose
        d = np.array([x, y]) - p[:2]
        n = np.hypot(*d)
        c, s = np.cos(p[2]), np.sin(p[2])
        e = wrap(a - p[2])
        if n > 0.5:
            h = wrap(np.arctan2(d[1], d[0]) - p[2])
            self.order(0.7 * max(0, np.cos(h)), 0, np.clip(2.2 * h, -1.1, 1.1))
            return False
        self.order(
            np.clip(1.6 * (c * d[0] + s * d[1]), -0.3, 0.4),
            np.clip(1.8 * (c * d[1] - s * d[0]), -0.25, 0.25),
            np.clip(2 * e, -0.9, 0.9),
        )
        return n < tol[0] and abs(e) < tol[1]


def fetch(seed, watch=None, visual=False, limit=60, error=0.006, hand=None, extra=None):
    """Cube on the floor somewhere, box somewhere else. error: how wrongly the robot knows where the
    cube is, in metres. hand: something else that does the picking up, such as a trained network."""
    r = np.random.default_rng(seed)
    g = ArmDog(seed, visual=visual, extra=extra)
    m, d = g.m, g.d
    a, b = r.uniform(-2.5, 2.5), r.uniform(1.2, 2.2)
    cube = b * np.array([np.cos(a), np.sin(a)])
    q = m.joint("cube").qposadr[0]
    d.qpos[q : q + 2] = cube
    t = r.uniform(-0.7, 0.7)
    d.qpos[q + 3 : q + 7] = np.cos(t / 2), 0, 0, np.sin(t / 2)
    while True:
        a = r.uniform(-3, 3)
        box = r.uniform(1.4, 2.4) * np.array([np.cos(a), np.sin(a)])
        if np.hypot(*(box - cube)) > 1.4:
            break
    d.mocap_pos[0] = *box, 0
    mujoco.mj_forward(m, d)
    stage, since, blur = 0, 0, r.normal(0, error, 3) * (1, 1, 0.5)
    tries = 1
    lifted = False
    for k in range(int(limit * 50)):
        p = g.pose
        c = d.xpos[m.body("cube").id]
        see = c + blur
        since += 1
        go = lambda s: (s, 0)
        if stage == 0:  # walk up to the cube
            g.said = "Walking to the cube"
            g.stow()
            g.open = 0.045
            u = see[:2] - p[:2]
            h = np.arctan2(u[1], u[0])
            stand = see[:2] - 0.50 * u / np.hypot(*u)
            if g.face(*stand, h):
                stage, since = go(1)
        elif stage == 1 and hand:
            g.said = "Picking it up by sight"
            g.order(0, 0, 0)
            if since == 1:
                move, held = hand(g), 0
            move()
            held = held + 1 if c[2] > 0.2 else 0
            if held > 25:
                stage, since = go(5)
                lifted = True
            elif since > 500:
                stage, since = go(0)
                tries += 1
                blur = r.normal(0, error, 3) * (1, 1, 0.5)
        elif stage == 1:
            g.said = "Reaching down"
            g.order(0, 0, 0)
            e = g.reach(see + (0, 0, 0.11))
            stage, since = (
                go(2) if (e < 0.02 and since > 40) else go(0) if since > 200 else (stage, since)
            )
        elif stage == 2:
            e = g.reach(np.r_[see[:2], 0.022 + max(0, 0.09 - 0.002 * since)])
            stage, since = (
                go(3) if (since > 50 and e < 0.012) else go(0) if since > 170 else (stage, since)
            )
        elif stage == 3:
            g.said = "Grip"
            g.open = 0.0
            g.reach(hold := np.r_[see[:2], 0.022]) if since == 1 else g.reach(hold)
            stage, since = go(4) if since > 25 else (stage, since)
        elif stage == 4:
            g.said = "Lifting"
            g.reach(
                np.r_[
                    p[:2] + 0.42 * np.array([np.cos(p[2]), np.sin(p[2])]),
                    min(0.03 + 0.006 * since, 0.46),
                ]
            )
            if since > 90:
                if c[2] > 0.2:
                    stage, since = go(5)
                    lifted = True
                else:
                    stage, since = go(0)
                    tries += 1
                    blur = r.normal(0, error, 3) * (1, 1, 0.5)  # it slipped: look again, try again
        elif stage == 5:
            g.said = "Carrying it to the box"
            f = np.array([np.cos(p[2]), np.sin(p[2])])
            g.reach(np.r_[p[:2] + 0.40 * f, 0.46])
            u = box - p[:2]
            h = np.arctan2(u[1], u[0])
            if c[2] < 0.15:
                stage, since = go(0)
                tries += 1
            elif g.face(*(box - 0.58 * u / np.hypot(*u)), h, (0.06, 0.08)):
                stage, since = go(6)
        elif stage == 6:
            g.order(0, 0, 0)
            e = g.reach(np.r_[box, 0.33])
            stage, since = go(7) if (e < 0.03 and since > 30) or since > 200 else (stage, since)
        elif stage == 7:
            g.said = "Letting go"
            g.open = 0.045
            g.reach(np.r_[box, 0.33])
            stage, since = go(8) if since > 40 else (stage, since)
        else:
            g.said = "Done"
            g.order(-0.3 if since < 40 else 0, 0, 0)
            g.stow()
            if since > 100:
                break
        g.step()
        if watch:
            watch(g)
        if g.fallen:
            break
    c = d.xpos[m.body("cube").id]
    return dict(
        ok=bool(np.abs(c[:2] - box).max() < 0.125 and c[2] < 0.2 and not g.fallen),
        lifted=lifted,
        tries=tries,
        seconds=round(k * 0.02, 1),
        fell=bool(g.fallen),
    ), g


def door(seed, watch=None, visual=False, limit=60):
    """A closed door with a handle. It only opens while the handle is pressed down."""
    r = np.random.default_rng(seed)
    g = ArmDog(seed, True, visual)
    m, d = g.m, g.d
    x, y, a = r.uniform(-0.2, 0.5), r.uniform(-0.5, 0.5), r.uniform(-0.5, 0.5)
    d.qpos[:2] = x, y
    d.qpos[3], d.qpos[6] = np.cos(a / 2), np.sin(a / 2)
    q = m.joint("cube").qposadr[0]
    d.qpos[q : q + 3] = -3, 2, 0.03
    mujoco.mj_forward(m, d)
    J = m.joint("door").qposadr[0]
    stage = since = 0
    blur = r.normal(0, 0.005, 3)
    opened = False
    for k in range(int(limit * 50)):
        h = d.geom_xpos[m.geom("handle").id] + blur
        since += 1
        p = g.pose
        g.open = 0.0
        end = h + (0, -0.045, 0)
        point = np.array([0.94, 0, -0.34])
        if stage == 0:
            g.said = "Walking to the door"
            g.stow()
            stage, since = (1, 0) if g.face(2.2 - 0.80, 0.20, 0.0, (0.04, 0.05)) else (stage, since)
        elif stage == 1:
            g.said = "Reaching for the handle"
            g.order(0, 0, 0)
            over = since > 45
            e = g.reach(end + ((-0.005, 0, 0.055) if over else (-0.12, 0, 0.10)), point)
            stage, since = (
                (3, 0)
                if not d.eq_active[0]
                else (2, 0)
                if over and e < 0.02 and since > 70
                else (0, 0)
                if since > 300
                else (stage, since)
            )
        elif stage == 2:
            g.said = "Pressing it down"
            g.reach(end + (0, 0, 0.055 - 0.0025 * since), point)
            stage, since = (
                (3, 0) if not d.eq_active[0] else (0, 0) if since > 90 else (stage, since)
            )
        elif stage == 3:
            g.said = "Pushing"
            w = d.qpos[J]
            n, along = np.array([np.cos(w), np.sin(w), 0]), np.array([-np.sin(w), np.cos(w), 0])
            g.reach(
                end + (0.04 * n - (0, 0, 0.055))
                if since < 30
                else np.array([2.2, -0.47, 0])
                + 0.66 * along
                + 0.05 * n
                + (0, 0, 0.50 if since > 45 else 0.42),
                point,
            )  # a nudge at the handle, then the flat of the door
            g.order(
                0.35 if since > 45 else 0,
                np.clip(1.5 * (0.12 - p[1]), -0.2, 0.2),
                np.clip(-2 * p[2], -0.5, 0.5),
            )
            stage, since = (
                (4, 0) if w < -1.0 or p[0] > 2.05 else (0, 0) if since > 400 else (stage, since)
            )
        else:
            opened = True
            g.said = "Walking through"
            g.stow()
            dy = 0.10 - p[1]
            g.order(0.5, np.clip(1.5 * dy, -0.25, 0.25), np.clip(-2 * p[2], -0.8, 0.8))
            if p[0] > 3.1:
                break
        g.step()
        if watch:
            watch(g)
        if g.fallen:
            break
    return dict(
        ok=bool(p[0] > 3.1 and not g.fallen),
        opened=opened,
        seconds=round(k * 0.02, 1),
        fell=bool(g.fallen),
        stage=stage,
        angle=round(float(np.degrees(d.qpos[J]))),
    ), g


if __name__ == "__main__":
    if sys.argv[1] == "test":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        F, D = [fetch(i)[0] for i in range(n)], [door(i)[0] for i in range(n)]
        s = dict(
            tries=n,
            cube_in_the_box=sum(f["ok"] for f in F),
            first_grip=sum(f["ok"] and f["tries"] == 1 for f in F),
            seconds=float(np.median([f["seconds"] for f in F if f["ok"]] or [0])),
            door_opened=sum(q["opened"] for q in D),
            through_the_door=sum(q["ok"] for q in D),
            falls=sum(q["fell"] for q in F + D),
        )
        print(s)
        json.dump(s, open("trained/arm/results.json", "w"), indent=1)
    else:
        import imageio

        from robodog.core.shot import Shot

        w = imageio.get_writer(sys.argv[2], fps=25, quality=8, macro_block_size=8)
        for f, kind in ((fetch, 0), (door, 1)):
            film = []

            def watch(g):
                if not film:
                    film.append(
                        Shot(w, g.m, far=1.9 + 0.5 * kind, tilt=-22, turn=130 if kind == 0 else 12)
                    )
                film[0](g.d, (g.d.qpos[0] + 0.15, g.d.qpos[1], 0.25), g.said)

            seed = int(sys.argv[3 + kind]) if len(sys.argv) > 3 + kind else 0
            print(f(seed, watch, True)[0])
            film[0].hold(1)
        w.close()
