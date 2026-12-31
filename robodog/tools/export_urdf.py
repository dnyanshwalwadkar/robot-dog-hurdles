"""Write a simple URDF of the robot (its collision shapes) for ROS.

python -m robodog.tools.export_urdf"""

import mujoco
import numpy as np

from robodog.core.robot import build_model

m = build_model()
out = [
    '<?xml version="1.0"?>',
    '<robot name="go2">',
    '  <material name="body"><color rgba="0.85 0.87 0.9 1"/></material>',
    '  <material name="leg"><color rgba="0.25 0.27 0.32 1"/></material>',
]
v = lambda a: " ".join(f"{x:.5g}" for x in a)
rpy = lambda q: (
    np.arctan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)),
    np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1)),
    np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)),
)
name = lambda b: "base_link" if m.body(b).name == "base" else m.body(b).name
for b in range(1, m.nbody):
    out.append(f'  <link name="{name(b)}">')
    for g in np.flatnonzero(m.geom_bodyid == b):
        s, t = m.geom_size[g], m.geom_type[g]
        G = mujoco.mjtGeom
        shape = {
            G.mjGEOM_SPHERE: f'<sphere radius="{s[0]:.4g}"/>',
            G.mjGEOM_CAPSULE: f'<cylinder radius="{s[0]:.4g}" length="{2 * (s[1] + s[0]):.4g}"/>',
            G.mjGEOM_CYLINDER: f'<cylinder radius="{s[0]:.4g}" length="{2 * s[1]:.4g}"/>',
            G.mjGEOM_BOX: f'<box size="{v(2 * s)}"/>',
        }.get(G(int(t)))
        if shape:
            out.append(
                f'    <visual><origin xyz="{v(m.geom_pos[g])}" rpy="{v(rpy(m.geom_quat[g]))}"/><geometry>{shape}</geometry><material name="{"body" if b == 1 else "leg"}"/></visual>'
            )
    if b > 1:
        out.append(
            f'    <inertial><origin xyz="{v(m.body_ipos[b])}" rpy="{v(rpy(m.body_iquat[b]))}"/><mass value="{m.body_mass[b]:.5g}"/><inertia ixx="{m.body_inertia[b][0]:.5g}" iyy="{m.body_inertia[b][1]:.5g}" izz="{m.body_inertia[b][2]:.5g}" ixy="0" ixz="0" iyz="0"/></inertial>'
        )
    out.append("  </link>")
for j in range(1, m.njnt):
    b = m.jnt_bodyid[j]
    lo, hi = m.jnt_range[j]
    f = m.actuator_forcerange[j - 1, 1]
    out.append(
        f'  <joint name="{m.joint(j).name}" type="revolute"><parent link="{name(m.body_parentid[b])}"/><child link="{name(b)}"/><origin xyz="{v(m.body_pos[b])}" rpy="{v(rpy(m.body_quat[b]))}"/><axis xyz="{v(m.jnt_axis[j])}"/><limit lower="{lo:.4g}" upper="{hi:.4g}" effort="{f:.4g}" velocity="30"/></joint>'
    )
out.append(
    '  <link name="head_camera"/>\n  <joint name="head_camera_joint" type="fixed"><parent link="base_link"/><child link="head_camera"/><origin xyz="0.33 0 0.06" rpy="-1.7104 0 -1.5708"/></joint>\n</robot>'
)
open("ros2/robodog_ros/urdf/go2.urdf", "w").write("\n".join(out) + "\n")
print(len(out), "lines")
