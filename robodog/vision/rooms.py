"""What the robot's own camera sees: rooms with everyday objects in them.

Every picture comes with the right answer (which object, where, how far), which is what makes it
possible to train and to grade the detector."""

import mujoco
import numpy as np

from robodog.core.robot import N_BOXES, build_model

W, H, FOVY = (
    224,
    160,
    58.0,
    # the camera: 224 x 160 pixels, on the head, looking slightly up, because the robot is only knee
    # high
)
F = H / 2 / np.tan(np.radians(FOVY / 2))
SPOT, UP = np.array([0.33, 0, 0.06]), np.radians(8)
CLASSES = ["ball", "box", "cone", "chair", "plant", "person"]
COLOURS = {
    "red": (0.85, 0.10, 0.08),
    "green": (0.12, 0.60, 0.18),
    "blue": (0.10, 0.25, 0.85),
    "yellow": (0.95, 0.78, 0.08),
    "purple": (0.50, 0.15, 0.65),
    "orange": (0.95, 0.42, 0.05),
}
SIZE = {
    "ball": (0.13, 0.26),
    "box": (0.16, 0.32),
    "cone": (0.16, 0.42),
    "chair": (0.24, 0.80),
    "plant": (0.20, 0.75),
    "person": (0.22, 1.65),
}  # half width and height, metres
G = mujoco.mjtGeom
PER = 10  # parts per object


def _cone(n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.vstack(
        [
            np.c_[0.112 * np.cos(a), 0.112 * np.sin(a), 0 * a],
            np.c_[0.014 * np.cos(a), 0.014 * np.sin(a), 0 * a + 0.4],
        ]
    )


def parts(kind, col, r):
    """One object as simple shapes: (type, size, position, rotation, colour)."""
    c = np.array(col)
    k = lambda f: (*np.clip(c * f, 0, 1), 1.0)
    wood = (0.45 + 0.2 * r.random(), 0.30 + 0.1 * r.random(), 0.18, 1.0)
    z = [1, 0, 0, 0]
    if kind == "ball":
        s = r.uniform(0.11, 0.15)
        return [(G.mjGEOM_SPHERE, [s, 0, 0], [0, 0, s], z, k(1))]
    if kind == "box":
        a, b, h = r.uniform(0.12, 0.19), r.uniform(0.12, 0.19), r.uniform(0.11, 0.18)
        return [
            (G.mjGEOM_BOX, [a, b, h], [0, 0, h], z, k(1)),
            (G.mjGEOM_BOX, [a + 0.002, 0.02, h + 0.002], [0, 0, h], z, k(0.7)),
        ]
    if kind == "cone":
        s, h = 0.14, 0.4
        return [
            (G.mjGEOM_BOX, [s, s, 0.012], [0, 0, 0.012], z, k(0.8)),
            (G.mjGEOM_MESH, [s * 0.8, h, 0], [0, 0, 0.02], z, k(1)),
            (
                G.mjGEOM_CYLINDER,
                [s * 0.52, 0.03, 0],
                [0, 0, 0.02 + h * 0.5],
                z,
                (0.95, 0.95, 0.95, 1),
            ),
        ]
    if kind == "chair":
        h, s = r.uniform(0.40, 0.46), 0.19
        leg = [
            (G.mjGEOM_CYLINDER, [0.014, h / 2, 0], [x * s, y * s, h / 2], z, wood)
            for x in (-1, 1)
            for y in (-1, 1)
        ]
        return leg + [
            (G.mjGEOM_BOX, [s + 0.02, s + 0.02, 0.018], [0, 0, h], z, k(1)),
            (G.mjGEOM_BOX, [0.015, s, 0.13], [-s, 0, h + 0.27], z, k(1)),
            (G.mjGEOM_BOX, [0.012, 0.012, 0.2], [-s, s, h + 0.2], z, wood),
            (G.mjGEOM_BOX, [0.012, 0.012, 0.2], [-s, -s, h + 0.2], z, wood),
        ]
    if kind == "plant":
        leaf = lambda: (
            0.10 + 0.12 * r.random(),
            0.38 + 0.25 * r.random(),
            0.10 + 0.1 * r.random(),
            1.0,
        )
        out = [
            (G.mjGEOM_CYLINDER, [0.13, 0.12, 0], [0, 0, 0.12], z, k(0.9)),
            (G.mjGEOM_CYLINDER, [0.015, 0.13, 0], [0, 0, 0.35], z, wood),
        ]
        for i in range(7):
            a, t = i * 0.9 + r.random(), r.uniform(0.3, 1.0)
            out.append(
                (
                    G.mjGEOM_ELLIPSOID,
                    [0.045, 0.012 + 0.01 * r.random(), 0.17],
                    [0.09 * np.cos(a), 0.09 * np.sin(a), 0.48 + 0.05 * r.random()],
                    [np.cos(t / 2), -np.sin(t / 2) * np.sin(a), np.sin(t / 2) * np.cos(a), 0],
                    leaf(),
                )
            )
        return out
    skin = [
        (0.96, 0.80, 0.69, 1),
        (0.78, 0.57, 0.44, 1),
        (0.55, 0.37, 0.26, 1),
        (0.36, 0.23, 0.16, 1),
    ][r.integers(4)]
    tr = (*(np.ones(3) * r.uniform(0.08, 0.35)), 1.0)
    w = r.uniform(-0.35, 0.35)
    C = G.mjGEOM_CAPSULE  # person, mid-step
    tilt = lambda a: [np.cos(a / 2), 0, np.sin(a / 2), 0]
    return [
        (C, [0.06, 0.33, 0], [np.sin(w) * 0.36, 0.09, 0.42], tilt(-w), tr),
        (C, [0.06, 0.33, 0], [-np.sin(w) * 0.36, -0.09, 0.42], tilt(w), tr),
        (G.mjGEOM_ELLIPSOID, [0.12, 0.19, 0.33], [0, 0, 1.08], z, k(1)),
        (C, [0.045, 0.25, 0], [-np.sin(w) * 0.22, 0.24, 1.05], tilt(w), k(0.9)),
        (C, [0.045, 0.25, 0], [np.sin(w) * 0.22, -0.24, 1.05], tilt(-w), k(0.9)),
        (G.mjGEOM_SPHERE, [0.11, 0, 0], [0, 0, 1.53], z, skin),
        (G.mjGEOM_ELLIPSOID, [0.115, 0.115, 0.08], [-0.02, 0, 1.59], z, (0.1, 0.07, 0.05, 1)),
        (C, [0.04, 0.05, 0], [0.03, 0.09, 0.06], tilt(np.pi / 2), (0.1, 0.1, 0.1, 1)),
        (C, [0.04, 0.05, 0], [0.03, -0.09, 0.06], tilt(np.pi / 2), (0.1, 0.1, 0.1, 1)),
    ]


class Rooms:
    """The visual world. The physics runs elsewhere; this copies the robot's pose and takes the
    picture."""

    def __init__(self, objects=10, art=0):
        """objects: how many it can hold. art: that many different pictures to hang on the walls,
        for finding the way by camera"""
        self.n = objects

        def edit(s):
            cam = s.body("base").add_camera(name="head")
            cam.pos = SPOT
            cam.fovy = FOVY
            c, d = np.cos(UP), np.sin(UP)
            R = np.array([[0, -d, -c], [-1, 0, 0], [0, c, -d]]).copy()
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.ravel())
            cam.quat = q
            mesh = s.add_mesh(name="cone")
            mesh.uservert = _cone().astype(np.float32).ravel()
            for i, name in enumerate(("plaster", "wood", "brick")):
                s.add_texture(
                    name=name,
                    type=mujoco.mjtTexture.mjTEXTURE_CUBE,
                    builtin=[
                        mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                        mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                        mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                    ][i],
                    rgb1=[0.8, 0.78, 0.74],
                    rgb2=[0.62, 0.6, 0.57],
                    width=64,
                    height=384,
                )
                s.add_material(name=name).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
            for i in range(art):
                s.add_texture(
                    name=f"art{i}",
                    type=mujoco.mjtTexture.mjTEXTURE_CUBE,
                    builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                    width=256,
                    height=1536,
                )
                s.add_material(name=f"art{i}").textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = (
                    f"art{i}"
                )
            for o in range(objects):
                b = s.worldbody.add_body(name=f"thing{o}", mocap=True)
                for p in range(PER):
                    b.add_geom(
                        name=f"thing{o}_{p}",
                        type=G.mjGEOM_BOX,
                        size=[0.01] * 3,
                        contype=0,
                        conaffinity=0,
                    )
                b.add_geom(
                    name=f"thing{o}_cone",
                    type=G.mjGEOM_MESH,
                    meshname="cone",
                    contype=0,
                    conaffinity=0,
                )

        self.m = m = build_model(visual=True, edit=edit)
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 960
        self.d = mujoco.MjData(m)
        self.ren = mujoco.Renderer(m, H, W)
        self.dep = mujoco.Renderer(m, H, W)
        self.dep.enable_depth_rendering()
        self.seg = mujoco.Renderer(m, H, W)
        self.seg.enable_segmentation_rendering()
        self.option = mujoco.MjvOption()
        self.option.geomgroup[2] = 0
        self.box0 = m.geom("obs0").id
        self.cam = m.camera("head").id
        self.kind = [None] * objects
        self.colour = [None] * objects
        self.xy = np.zeros((objects, 2))
        self.owner = np.full(m.ngeom, -1)
        self.walls = []
        for o in range(objects):
            for p in [f"thing{o}_{p}" for p in range(PER)] + [f"thing{o}_cone"]:
                self.owner[m.geom(p).id] = o
        for i in range(objects):
            self.remove(i)
        mujoco.mj_forward(m, self.d)
        self.floor = m.geom("floor").id

    def remove(self, i):
        self.kind[i] = None
        self.d.mocap_pos[i] = 0, 0, -9

    def put(self, i, kind, colour, x, y, yaw=0.0, r=None):
        """Object number i becomes a (colour) (kind) at x, y."""
        r = r or np.random.default_rng(i)
        m = self.m
        P = parts(kind, np.clip(np.array(COLOURS[colour]) + r.normal(size=3) * 0.03, 0, 1), r)
        used = 0
        for p in range(PER):
            g = m.geom(f"thing{i}_{p}").id
            m.geom_rgba[g, 3] = 0
        cg = m.geom(f"thing{i}_cone").id
        m.geom_rgba[cg, 3] = 0
        for t, size, pos, quat, rgba in P:
            if t == G.mjGEOM_MESH:
                g = cg
            else:
                g = m.geom(f"thing{i}_{used}").id
                used += 1
                m.geom_type[g] = t
                m.geom_size[g] = size
            m.geom_rgba[g] = rgba
            m.geom_sameframe[g] = 0
            m.geom_quat[g] = quat
            m.geom_pos[g] = pos
            m.geom_rbound[g] = 2
            if t == G.mjGEOM_MESH:
                k = m.mesh("cone").id
                m.geom_pos[g] = pos + m.mesh_pos[k]
                m.geom_quat[g] = m.mesh_quat[k]  # MuJoCo re-centres every mesh
        self.kind[i], self.colour[i] = kind, colour
        self.move(i, x, y, yaw)

    def move(self, i, x, y, yaw=0.0):
        self.xy[i] = x, y
        self.d.mocap_pos[i] = x, y, 0
        self.d.mocap_quat[i] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)

    def set_walls(self, B, r=None):
        """B: (x, y, half width, half depth[, height]) per wall. r: random colours, for training."""
        m = self.m
        self.walls = B
        names = ("plaster", "wood", "brick")
        mat = m.material(names[0 if r is None else r.integers(3)]).id
        base = (
            np.array([0.86, 0.84, 0.80])
            if r is None
            else r.uniform(0.35, 1, 3) * 0.4 + 0.6 * r.uniform(0.4, 1)
        )
        for i in range(N_BOXES):
            g = self.box0 + i
            if i < len(B):
                x, y, a, b = B[i][:4]
                h = B[i][4] if len(B[i]) > 4 else 0.9
                m.geom_size[g] = a, b, h / 2
                m.geom_pos[g] = x, y, h / 2
                m.geom_rgba[g] = (*np.clip(base * (1 - 0.06 * (i % 3)), 0, 1), 1)
                m.geom_matid[g] = mat
                m.geom_rbound[g] = np.hypot(np.hypot(a, b), h)
                m.geom_sameframe[g] = 0
            else:
                m.geom_pos[g] = 0, 0, -9
        if r is not None:
            m.mat_rgba[m.material("grid").id, :3] = r.uniform(0.3, 1.2, 3) * 0.5 + 0.5 * r.uniform(
                0.4, 1.1
            )
            m.vis.headlight.ambient[:] = r.uniform(0.15, 0.5)
            m.vis.headlight.diffuse[:] = r.uniform(0.1, 0.6)
            m.light_diffuse[0] = r.uniform(0.3, 0.95, 3)
            d = r.normal(size=3)
            d[2] = -abs(d[2]) - 0.6
            m.light_dir[0] = d / np.linalg.norm(d)

    def shoot(self, r):
        """The robot's own body and the shine on the floor are left out: seven times faster, and the
        camera hardly sees them."""
        r.update_scene(self.d, self.cam, self.option)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return r.render().copy()

    def look(self, qpos, seg=False):
        """-> colour picture, distance picture in metres (and which object each pixel is)"""
        d = self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_camlight(self.m, d)
        out = []
        for r in (self.ren, self.dep) + ((self.seg,) if seg else ()):
            out.append(self.shoot(r))
        if seg:
            s = out[2][..., 0]
            out[2] = np.where(
                (s >= 0) & (out[2][..., 1] == mujoco.mjtObj.mjOBJ_GEOM),
                self.owner[np.maximum(s, 0)],
                -1,
            )
        return out

    def answers(self, seg, least=14):
        """The right answer for a picture: (class, x0, y0, x1, y1, object number) for everything
        visible."""
        out = []
        for i in range(self.n):
            if self.kind[i] is None:
                continue
            y, x = np.nonzero(seg == i)
            if len(x) >= least and max(np.ptp(x), np.ptp(y)) >= 4:
                out.append(
                    (CLASSES.index(self.kind[i]), x.min(), y.min(), x.max() + 1, y.max() + 1, i)
                )
        return out
