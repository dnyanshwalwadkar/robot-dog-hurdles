"""What the robot senses, as plain numpy, so that it also runs where PyTorch isn't installed (such
as the ROS 2 nodes)."""

import numpy as np

from robodog.core import courses
from robodog.core.robot import HOME, SIM_DT, SUBSTEPS

CTRL_DT = SIM_DT * SUBSTEPS
SPEED = 0.7  # target walking speed, m/s
GAIT_HZ = 2.0  # steps per second for each leg
PHASE = np.array([0, 0.5, 0.5, 0])  # trot: diagonal legs move together
ACTION_SCALE = np.tile([0.2, 0.45, 0.45], 4)  # policy output -> joint angle offset (rad)
SCAN_X, SCAN_Y = np.meshgrid(np.linspace(-0.45, 0.9, 16), [-0.15, 0, 0.15], indexing="ij")
SCAN_X, SCAN_Y = SCAN_X.ravel(), SCAN_Y.ravel()
N_OBS = 3 + 3 + 3 + 2 + 12 + 12 + 12 + 2 + len(SCAN_X)


def quat_rotmat(q):
    w, x, y, z = q.T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(-1, 3, 3)


def make_obs(qpos, qvel, last_action, t, packed):
    """Everything the robot can sense. This is the ONLY input to the neural network."""
    R = quat_rotmat(qpos[:, 3:7])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    px = qpos[:, :1] + c * SCAN_X - s * SCAN_Y
    py = qpos[:, 1:2] + s * SCAN_X + c * SCAN_Y
    scan = qpos[:, 2:3] - 0.30 - courses.height_at(packed, px, py)  # terrain height around the body
    ph = 2 * np.pi * GAIT_HZ * t
    return np.concatenate(
        [
            np.einsum("nji,nj->ni", R, qvel[:, :3]) * 2,  # body velocity
            qvel[:, 3:6] * 0.25,  # rotation rate (gyro)
            R[:, 2, :],  # which way is up
            np.stack([yaw, np.clip(qpos[:, 1], -1, 1)], -1)
            * 2,  # heading and position across the lane
            qpos[:, 7:] - HOME,
            qvel[:, 6:] * 0.05,  # joint angles and speeds
            last_action,
            np.stack([np.sin(ph), np.cos(ph)], -1),  # rhythm clock
            np.clip(scan, -1, 1) * 5,
        ],
        -1,
    ).astype(np.float32)
