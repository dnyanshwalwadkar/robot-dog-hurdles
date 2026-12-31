"""Explore with Nav2: keep driving to the nearest edge of SLAM Toolbox's map until nothing is left,
then go to the /target."""

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy import ndimage
from tf2_ros import Buffer, TransformListener


class Explore(Node):
    def __init__(self):
        super().__init__("explore")
        self.x = self.y = float("nan")
        self.map = None
        self.tried = []
        self.number = 0
        self.goal_handle = None
        self.last = (9e9, 9e9)
        self.still = 0
        self.fails = 0
        self.busy = None
        self.final = False
        self.done = False
        self.quiet = 0
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            PoseStamped,
            "target",
            lambda m: (
                setattr(self, "x", m.pose.position.x),
                setattr(self, "y", m.pose.position.y),
            ),
            q,
        )
        self.create_subscription(OccupancyGrid, "map", lambda m: setattr(self, "map", m), q)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.go = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_timer(1.0, self.think, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def edges(self):
        """For every edge (free cells of the map that touch never-seen ones): the nearest spot with
        enough room for the dog."""
        m = self.map
        g = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        free = (g >= 0) & (g < 50)
        unknown = ndimage.binary_dilation(np.pad(g < 0, 1, constant_values=True))[
            1:-1, 1:-1
        ]  # what lies beyond the map's border is unknown too
        room = ndimage.distance_transform_edt(g < 50) * m.info.resolution
        e = free & unknown & (room > 0.15)
        L, n = ndimage.label(e, np.ones((3, 3)))
        out = []
        wide = np.argwhere(free & (room > 0.42))
        for k in range(1, n + 1):
            p = np.argwhere(L == k)
            if len(p) >= 5 and len(wide):
                c = wide[np.argmin(np.hypot(*(wide - p.mean(0)).T))]
                out.append(
                    (
                        m.info.origin.position.x + (c[1] + 0.5) * m.info.resolution,
                        m.info.origin.position.y + (c[0] + 0.5) * m.info.resolution,
                    )
                )
        return out

    def think(self):
        if self.map is None or self.done or not self.go.server_is_ready():
            return
        try:
            t = self.tf.lookup_transform(
                "map", "base_link", rclpy.time.Time()
            ).transform.translation
        except Exception:
            return
        if (
            self.busy
        ):  # watchdog: no movement for 10 seconds means the goal is stuck. Cancel and choose again
            if np.hypot(t.x - self.last[0], t.y - self.last[1]) > 0.12:
                self.last = (t.x, t.y)
                self.still = 0
            self.still += 1
            if self.still > 10:
                self.get_logger().warn("No progress, trying again")
                self.goal_handle and self.goal_handle.cancel_goal_async()
                self.finished(False, self.number)
            return
        self.last, self.still = (t.x, t.y), 0
        E = [
            e
            for e in self.edges()
            if np.hypot(e[0] - t.x, e[1] - t.y) > 0.3
            and sum(np.hypot(e[0] - s[0], e[1] - s[1]) < 0.25 for s in self.tried) < 3
        ]  # give up on a spot after three visits
        if E:
            self.quiet = self.fails = 0
            self.send(min(E, key=lambda e: np.hypot(e[0] - t.x, e[1] - t.y)))
        else:
            self.quiet += 1
            if self.quiet < 4:
                return
            if np.isnan(self.x):
                self.done = True
                self.get_logger().info("MAP COMPLETE")
                return
            self.fails or self.get_logger().info("MAP COMPLETE. Going to the target")
            self.final = True
            self.send((self.x, self.y))

    def send(self, p):
        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = map(float, p)
        g.pose.pose.orientation.w = 1.0
        self.busy = p
        self.get_logger().info(f"Driving to {p[0]:.2f}, {p[1]:.2f}")
        self.number += 1
        self.goal_handle = None
        n = self.number
        self.go.send_goal_async(g).add_done_callback(lambda f: self.accepted(f, n))

    def accepted(self, f, n):
        h = self.goal_handle = f.result()
        if not h.accepted:
            self.finished(False, n)
            return
        h.get_result_async().add_done_callback(
            lambda f: self.finished(f.result().status == GoalStatus.STATUS_SUCCEEDED, n)
        )

    def finished(self, ok, n):
        if n != self.number or self.busy is None:
            return  # an old goal reporting late
        self.tried.append(self.busy)
        self.busy = None
        if not self.final:
            return
        self.fails += not ok
        self.done = ok or self.fails > 5
        self.final = False
        if self.done:
            self.get_logger().info("ARRIVED at the target" if ok else "Could not reach the target")


def main():
    rclpy.init()
    n = Explore()
    while rclpy.ok() and not n.done:
        rclpy.spin_once(n, timeout_sec=0.5)


if __name__ == "__main__":
    main()
