"""Pack the steering brain for the C++ node, and 6 seconds of walking to test it with.

python -m robodog.tools.export_cpp"""

import struct

import numpy as np

from robodog.core.senses import CTRL_DT, quat_rotmat
from robodog.core.single import Brain, SingleDog

HOME = "ros2/robodog_brain/"


def state(dog):
    """The 36 numbers a real robot would send: time, height, tilt, speeds and joints."""
    q, v = dog.d.qpos, dog.d.qvel
    body = quat_rotmat(q[None, 3:7])[0].T @ v[:3]
    return np.r_[dog.t + CTRL_DT, q[2], q[3:7], body, v[3:6], q[7:19], v[6:18]]


if __name__ == "__main__":
    layers = Brain().L
    with open(HOME + "weights/steer.bin", "wb") as f:
        f.write(struct.pack("<4sI", b"RDOG", len(layers)))
        for w, b in layers:
            f.write(struct.pack("<II", *w.shape))
            f.write(np.ascontiguousarray(w, "<f4").tobytes() + b.astype("<f4").tobytes())
    dog, rows = SingleDog(seed=1), []
    for order in ((0, 0, 0), (0.7, 0, 0), (0.5, 0.2, 0.8), (-0.4, 0, -1), (0, -0.3, 0), (1, 0, 0)):
        dog.order(*order)
        for _ in range(50):
            now = state(dog)
            dog.step()
            rows.append(np.r_[now, order, dog.d.ctrl[:12]])
    np.array(rows, "<f8").tofile(HOME + "test/examples.bin")
    print(len(rows), "examples. Fallen:", dog.fallen)
