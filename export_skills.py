"""Put trained skills into the browser playground (docs/play.html).   python export_skills.py"""
import base64, json
import numpy as np
from stable_baselines3 import PPO
out = {}
for s in ("steer", "tricks", "backflip", "getup"):
    d = PPO.load(f"trained/skills/{s}.zip", device="cpu").policy.state_dict(); L = []
    for k in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"):
        w, b = d[k + ".weight"].numpy().astype("<f4"), d[k + ".bias"].numpy().astype("<f4")
        L.append(dict(rows=w.shape[0], cols=w.shape[1], w=base64.b64encode(w.tobytes()).decode(), b=base64.b64encode(b.tobytes()).decode()))
    out[s] = L
open("docs/play-brains.js", "w").write("// Trained skill brains: layer sizes, then weights as base64 float32. Made by export_skills.py.\nexport default " + json.dumps(out) + ";\n")
