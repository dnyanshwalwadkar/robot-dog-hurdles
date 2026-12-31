"""Builds the MuJoCo world: a Unitree Go2 robot dog plus a pool of boxes used as obstacles."""

import os

import mujoco
import numpy as np

HERE = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # the top of the repository
LEGS = ["FL", "FR", "RL", "RR"]  # front-left, front-right, rear-left, rear-right
N_BOXES = 24  # obstacle boxes available in every world
LANE_HALF = 0.75  # the track is 1.5 m wide
HOME = np.tile([0.0, 0.9, -1.8], 4)  # standing pose: (hip, thigh, knee) per leg, radians
KP, KD = 35.0, 0.8  # motor stiffness / damping
SIM_DT, SUBSTEPS = 0.004, 5  # physics at 250 Hz, the brain decides at 50 Hz


def build_model(visual=False, edit=None):
    """visual=True keeps the detailed meshes for rendering; training drops them to save memory."""
    spec = mujoco.MjSpec.from_file(os.path.join(HERE, "assets", "unitree_go2", "go2.xml"))
    o = spec.option
    o.timestep = SIM_DT
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    o.impratio = 1
    o.iterations, o.ls_iterations = 6, 10
    # obstacle boxes are resized at run time, so skip the pre-computed bounding tree
    o.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE

    # Robot parts collide with the world, not with each other (big speed-up).
    for g in list(spec.geoms):
        if g.classname.name == "visual":
            if not visual:
                spec.delete(g)
            continue
        g.contype, g.conaffinity = 0, 1
        if g.classname.name == "foot":
            g.condim = 3
            g.solimp[:3] = [0.9, 0.95, 0.002]
        # simple capsules are much cheaper than cylinders and thin boxes
        elif g.parent.name.endswith("thigh"):
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            g.size = [0.017, 0.085, 0]
        elif g.parent.name.endswith("calf"):
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        elif g.parent.name.endswith("hip"):
            g.contype, g.conaffinity = 0, 0

    if not visual:
        for m in list(spec.meshes):
            spec.delete(m)

    # Position-controlled motors: the policy outputs target joint angles.
    for a in spec.actuators:
        lim = 45.43 if a.name.endswith("calf") else 23.7
        a.set_to_position(kp=KP, kv=KD)
        a.ctrllimited = False
        a.forcelimited = True
        a.forcerange = [-lim, lim]
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.damping[0] = 0.1

    # Sensors
    base = spec.body("base")
    base.add_site(
        name="belly", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.12, 0.13], rgba=[0, 0, 0, 0]
    )
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    for leg in LEGS:
        calf = spec.body(leg + "_calf")
        calf.add_site(
            name=leg + "_foot", pos=[-0.002, 0, -0.213], size=[0.028] * 3, rgba=[0, 0, 0, 0]
        )
        calf.add_site(
            name=leg + "_shin",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.01, 0, -0.09],
            size=[0.05, 0.03, 0.093],
            rgba=[0, 0, 0, 0],
        )

    def sensor(t, name, ot=O.mjOBJ_SITE):
        spec.add_sensor(type=t, objtype=ot, objname=name)

    for leg in LEGS:
        sensor(S.mjSENS_FRAMEPOS, leg + "_foot")
    for leg in LEGS:
        sensor(S.mjSENS_FRAMELINVEL, leg + "_foot")
    for leg in LEGS:
        sensor(S.mjSENS_TOUCH, leg + "_foot")
    for leg in LEGS:
        sensor(S.mjSENS_TOUCH, leg + "_shin")
    sensor(S.mjSENS_TOUCH, "belly")
    for a in spec.actuators:
        sensor(S.mjSENS_ACTUATORFRC, a.name, O.mjOBJ_ACTUATOR)

    # World: ground, lights and the obstacle pool
    w = spec.worldbody
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.72, 0.82, 0.90],
        rgb2=[0.95, 0.96, 0.97],
        width=256 if visual else 8,
        height=1536 if visual else 48,
    )
    n = 512 if visual else 8
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.80, 0.82, 0.84],
        rgb2=[0.74, 0.765, 0.79],
        width=n,
        height=n,
    )
    m = spec.add_material(name="grid", texrepeat=[2, 2], texuniform=True, reflectance=0.05)
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    w.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        material="grid",
        contype=1,
        conaffinity=0,
        friction=[0.8, 0.02, 0.01],
    )
    w.add_light(
        pos=[0, 0, 6],
        dir=[0.3, 0.35, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.75, 0.75, 0.72],
        castshadow=True,
    )
    for i in range(N_BOXES):
        w.add_geom(
            name=f"obs{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.1, 0.1, 0.1],
            pos=[0, 0, -5],
            contype=1,
            conaffinity=0,
            friction=[0.8, 0.02, 0.01],
            rgba=[0.9, 0.45, 0.2, 1],
        )
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.quality.shadowsize = 2048
    if edit:
        edit(spec)  # add things to the world before it is built
    return spec.compile()
