"""Save brains as plain numpy arrays, for programs without PyTorch.

python -m robodog.tools.export_numpy"""

import os

import numpy as np
from stable_baselines3 import PPO

os.makedirs("trained/numpy", exist_ok=True)
for n in ("steer", "real", "tricks", "getup", "laden"):
    s = PPO.load(
        f"trained/{'arm' if n == 'laden' else 'skills'}/{n}.zip", device="cpu"
    ).policy.state_dict()
    np.savez_compressed(
        f"trained/numpy/{n}.npz",
        **{
            f"{k}{i}": s[f"{l}.{v}"].numpy()
            for i, l in enumerate(
                ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
            )
            for k, v in (("w", "weight"), ("b", "bias"))
        },
    )
    print(n)
