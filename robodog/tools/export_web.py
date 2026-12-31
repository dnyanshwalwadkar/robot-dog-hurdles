"""Export robot, meshes and trained networks for the browser demo.

python -m robodog.tools.export_web docs brain-trained=my_robot/policy.zip"""

import base64
import json
import os
import sys

import fast_simplification
import mujoco
import numpy as np
from stable_baselines3 import PPO

from robodog.core import robot

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
# keep the uncompiled spec so it can be written as XML
keep = {}
orig = mujoco.MjSpec.compile
mujoco.MjSpec.compile = lambda self: (keep.__setitem__("s", self), orig(self))[1]
robot.build_model()
open(f"{out}/robot.xml", "w").write(keep["s"].to_xml())
m = robot.build_model(visual=True)
parts, blob, off = [], [], 0
for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]].astype(np.float32)
    f = m.mesh_face[m.mesh_faceadr[k] :][: m.mesh_facenum[k]].astype(np.int32)
    _, i, inv = np.unique(
        np.round(v, 5), axis=0, return_index=True, return_inverse=True
    )  # weld seams first
    v, f = v[i], inv.reshape(-1)[f].astype(np.int32)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f) > 2500:
        v, f = fast_simplification.simplify(v, f, target_count=max(2500, int(len(f) * 0.3)), agg=2)
    v, f = np.asarray(v, np.float32), np.asarray(f)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    v = (v @ R.reshape(3, 3).T + m.geom_pos[g]).astype("<f4")
    f = f.astype("<u4")
    mat = m.geom_matid[g]
    parts.append(
        dict(
            body=m.body(m.geom_bodyid[g]).name,
            rgba=[round(float(c), 3) for c in m.mat_rgba[mat]],
            v=[off, len(v)],
            f=[off + v.nbytes, len(f)],
        )
    )
    blob += [v.tobytes(), f.tobytes()]
    off += v.nbytes + f.nbytes
open(f"{out}/dog-mesh.js", "w").write(
    '// Robot body triangles (float32 / uint32), base64. Layout is described in dog.json.\nexport default "'
    + base64.b64encode(b"".join(blob)).decode()
    + '";\n'
)
json.dump(parts, open(f"{out}/dog.json", "w"))
print("mesh bytes", off, "faces", sum(p["f"][1] for p in parts))
for a in sys.argv[2:]:
    name, path = a.split("=")
    sd = PPO.load(path, device="cpu").policy.state_dict()
    L = ["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"]
    json.dump(
        [
            dict(
                rows=sd[l + ".weight"].shape[0],
                cols=sd[l + ".weight"].shape[1],
                w=[float(f"{x:.5g}") for x in sd[l + ".weight"].flatten().tolist()],
                b=[float(f"{x:.5g}") for x in sd[l + ".bias"].tolist()],
            )
            for l in L
        ],
        open(f"{out}/{name}.json", "w"),
    )
