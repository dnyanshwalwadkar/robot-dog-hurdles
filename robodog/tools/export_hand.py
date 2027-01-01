"""Pack the arm that picks up by sight for the browser demo: docs/brains/hand.js (16-bit numbers) and
docs/robot-see.xml, the robot with its two small cameras.

python -m robodog.tools.export_hand"""

import base64
import json

import numpy as np

from robodog.arm import pick
from robodog.arm.learned_pick import add_cameras, load
from robodog.core.robot import build_model

USED = ("eyes", "state", "encoder", "decoder", "queries", "out")


def world():
    """The world of pick.py with the cameras, as text."""
    keep, old = {}, pick.build_model
    pick.build_model = lambda visual=False, edit=None: build_model(
        visual, lambda s: (edit(s), keep.update(s=s))
    )
    try:
        pick.world(extra=add_cameras)
    finally:
        pick.build_model = old
    return keep["s"].to_xml()


def weights():
    net, out = load(), {}
    for name, x in net.state_dict().items():
        if name.split(".")[0].split("_")[0] in (*USED, "action"):
            a = x.numpy()
            kind = np.float32 if a.size < 2000 else np.float16
            text = base64.b64encode(np.ascontiguousarray(a, kind).tobytes()).decode()
            out[name] = [list(a.shape), int(kind is np.float16), text]
    # when it acts, the style is always zero, and only the offset of that layer is left
    a = net.style.bias.detach().numpy().astype(np.float32)
    out["style"] = [list(a.shape), 0, base64.b64encode(a.tobytes()).decode()]
    return out


if __name__ == "__main__":
    open("docs/robot-see.xml", "w").write(world())
    note = "// Trained weights of the arm that picks up by sight. Made by export_hand.py.\n"
    open("docs/brains/hand.js", "w").write(note + "export default " + json.dumps(weights()) + ";\n")
