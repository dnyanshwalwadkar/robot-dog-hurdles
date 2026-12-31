"""Pack the arm for the browser demo: the two worlds and the legs brain that is used to its weight.

python -m robodog.tools.export_arm"""

import base64
import json

import numpy as np

import robodog.arm.pick as pick
from robodog.core.robot import build_model


def world(door):
    keep = {}
    old = pick.build_model

    def build(visual=False, edit=None):
        return build_model(visual, lambda s: (edit(s), keep.update(s=s)))

    pick.build_model = build
    try:
        pick.world(door)
    finally:
        pick.build_model = old
    return keep["s"].to_xml()


if __name__ == "__main__":
    for name, door in (("arm", False), ("door", True)):
        open(f"docs/robot-{name}.xml", "w").write(world(door))
    z = np.load(pick.LEGS)
    pack = lambda a: base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()
    layers = [
        dict(
            rows=z[f"w{i}"].shape[0],
            cols=z[f"w{i}"].shape[1],
            w=pack(z[f"w{i}"]),
            b=pack(z[f"b{i}"]),
        )
        for i in range(3)
    ]
    open("docs/brains/laden.js", "w").write(
        f"// Trained weights, base64 float32. Made by export_arm.py.\nexport default {json.dumps(dict(kind='mlp', layers=layers))};\n"
    )
