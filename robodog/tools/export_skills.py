"""Put every trained brain into the browser lab (docs/play.html).

python -m robodog.tools.export_skills"""

import base64
import json

import mujoco
import torch
from stable_baselines3 import PPO

from robodog.skills.skills_more import build_with_load


def pack(w):
    return base64.b64encode(w.detach().numpy().astype("<f4").tobytes()).decode()


def save(name, layers, kind="mlp"):
    open(f"docs/brains/{name}.js", "w").write(
        f"// Trained weights, base64 float32. Made by export_skills.py.\nexport default {json.dumps(dict(kind=kind, layers=layers))};\n"
    )


FILES = {
    "walk": "trained/policy.zip",
    "jump": "trained/jump.zip",
    **{
        s: f"trained/skills/{s}.zip"
        for s in (
            "steer",
            "gaps",
            "slopes",
            "run",
            "getup",
            "onebrain",
            "tricks",
            "carry",
            "crawl",
            "navigator",
            "real",
            "backflip",
        )
    },
}
for name, f in FILES.items():
    d = PPO.load(f, device="cpu").policy.state_dict()
    save(
        name,
        [
            dict(
                rows=d[k + ".weight"].shape[0],
                cols=d[k + ".weight"].shape[1],
                w=pack(d[k + ".weight"]),
                b=pack(d[k + ".bias"]),
            )
            for k in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
        ],
    )
d = torch.load("trained/skills/camera.pt")
save(
    "camera",
    {
        k: dict(rows=v.shape[0], cols=v.shape[1] if v.ndim > 1 else 1, w=pack(v))
        for k, v in d.items()
        if not k.startswith("map")
    },
    "camera",
)

keep, orig = {}, mujoco.MjSpec.compile  # the robot with a tray and a loose box, as XML
mujoco.MjSpec.compile = lambda self: (keep.__setitem__("s", self), orig(self))[1]
build_with_load()
mujoco.MjSpec.compile = orig
open("docs/robot-load.xml", "w").write(keep["s"].to_xml())
