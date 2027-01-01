"""The simulated robot dog as a ROS 2 node. To the rest of ROS it looks like a real one.

Listens to  /cmd_vel (geometry_msgs/Twist)
Publishes   /scan  /odom  /imu  /joint_states  /clock  and the transform odom -> base_link
            /target (where the goal of this maze is)
            /camera/image  /camera/depth  /camera/info  (with camera:=true)
The trained steering brain does the walking. With brain:=cpp it runs in its own C++ node
(robodog_brain): this node then publishes /body_state and obeys /joint_targets. The odometry drifts, as on a real robot."""

import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, LaserScan
from tf2_ros import TransformBroadcaster

sys.path.insert(0, os.environ.get("ROBODOG", os.getcwd()))  # the top folder of the repository
from robodog.core.senses import quat_rotmat  # noqa: E402
from robodog.core.single import SingleDog  # noqa: E402
from robodog.navigation.mazes import closed_maze  # noqa: E402

RAYS, FAR = 360, 6.0


class Dog(Node):
    def __init__(self):
        super().__init__("robodog")
        p = lambda n, v: self.declare_parameter(n, v).value
        self.rate = p("speed", 1.0)
        size, seed = p("maze", 4), p("seed", 1)
        self.eyes = p("camera", False)
        B, self.goal = closed_maze(np.random.default_rng(seed), size)
        self.dog = SingleDog(B[B[:, 0] > -50], seed=seed)
        self.odom = np.zeros(3)
        self.k = 0
        self.names = [self.dog.m.joint(j).name for j in range(1, 13)]
        self.last_order = 0.0
        self.falls = 0
        pub = self.create_publisher
        self.pub = dict(
            scan=pub(LaserScan, "scan", 10),
            odom=pub(Odometry, "odom", 10),
            imu=pub(Imu, "imu", 10),
            joints=pub(JointState, "joint_states", 10),
            clock=pub(Clock, "clock", 10),
        )
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.drive, 10)
        self.outside = p("brain", "python") == "cpp"
        self.targets, self.answered, self.late = None, 0, 0
        if self.outside:
            self.pub["state"] = pub(Odometry, "body_state", 1)
            self.create_subscription(JointState, "joint_targets", self.obey, 1)
        if self.eyes:
            from robodog.vision.rooms import Rooms

            self.rooms = Rooms(4, seed)
            self.rooms.set_walls([(*w[:4], w[4]) for w in self.dog.walls])
            self.pub.update(
                image=pub(Image, "camera/image", 2),
                depth=pub(Image, "camera/depth", 2),
                info=pub(CameraInfo, "camera/info", 2),
            )
        self.target = pub(
            PoseStamped, "target", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        t = PoseStamped()
        t.header.frame_id = "map"
        t.pose.position.x, t.pose.position.y = map(float, self.goal)
        t.pose.orientation.w = 1.0
        self.target.publish(t)
        self.there = False
        self.create_timer(0.02 / self.rate, self.tick, clock=rclpy.clock.Clock())
        self.get_logger().info(
            f"Ready. The target is at x {self.goal[0]:.2f}, y {self.goal[1]:.2f} from where the dog stands"
        )

    def drive(self, m):
        self.dog.order(
            np.clip(m.linear.x, -0.6, 1.0),
            np.clip(m.linear.y, -0.4, 0.4),
            np.clip(m.angular.z, -1.2, 1.2),
        )
        self.last_order = self.dog.t

    def obey(self, m):
        """Joint targets from the C++ brain."""
        self.targets = np.array(m.position)
        self.answered = round((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) / 0.02)

    def tick(self):
        d = self.dog
        if d.t - self.last_order > 0.6:
            d.order(0, 0, 0)  # nobody is steering: stand still
        if self.outside:
            if self.targets is None:  # the brain hasn't answered yet: wait for it
                return self.body(Time(seconds=d.t).to_msg(), d.odometry())
            self.late += self.answered != self.k
            d.step(self.targets)
        else:
            d.step()
        self.k += 1
        now = Time(seconds=d.t).to_msg()
        self.pub["clock"].publish(Clock(clock=now))
        v = d.odometry()
        a = self.odom[2]
        self.odom += (
            np.array(
                [np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1], v[2]]
            )
            * 0.02
        )
        off = np.hypot(*(d.pose[:2] - self.goal))
        if not self.there and off < 0.4 and np.abs(d.want).sum() < 0.05:
            self.there = True
            self.get_logger().info(
                f"TRUE POSITION: standing {off * 100:.0f} cm from the target after {d.t:.0f} s. The odometry alone is {100 * np.hypot(*(self.odom[:2] - d.pose[:2])):.0f} cm off"
            )
        if self.k % 1000 == 0:
            late = f", {self.late} late answers from the brain" if self.outside else ""
            self.get_logger().info(f"{d.t:.0f} s, at {d.pose[0]:.1f}, {d.pose[1]:.1f}{late}")
        if d.fallen:
            self.get_logger().error("The dog fell over", once=True)
        if self.k % 2 == 0 or self.outside:
            self.body(now, v)
        if self.k % 5 == 0:
            r = d.laser(RAYS, FAR)
            s = LaserScan()
            s.header.stamp, s.header.frame_id = now, "base_link"
            s.angle_min, s.angle_increment = -np.pi, 2 * np.pi / RAYS
            s.angle_max = s.angle_min + s.angle_increment * (RAYS - 1)
            s.range_min, s.range_max = 0.05, FAR - 0.01
            s.scan_time = 0.1
            s.ranges = [float(x) if x < FAR else float("inf") for x in r]
            self.pub["scan"].publish(s)
        if self.eyes and self.k % 10 == 0:
            self.look(now)

    def body(self, now, v):
        d, (x, y, a) = self.dog, self.odom
        q = d.d.qpos
        R = quat_rotmat(q[None, 3:7])[0]
        pitch, roll = np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[2, 1], R[2, 2])
        cr, sr, cp, sp, cy, sy = (f(u / 2) for u in (roll, pitch, a) for f in (np.cos, np.sin))
        Q = [
            float(u)
            for u in (
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            )
        ]
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = now, "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (
            float(x),
            float(y),
            float(q[2]),
        )
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = Q
        self.tf.sendTransform(t)
        o = Odometry()
        o.header, o.child_frame_id = t.header, "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        o.pose.pose.orientation = r
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = map(float, v)
        self.pub["odom"].publish(o)
        j = JointState()
        j.header.stamp = now
        j.name = self.names
        j.position = [float(u) for u in q[7:19]]
        j.velocity = [float(u) for u in d.d.qvel[6:18]]
        self.pub["joints"].publish(j)
        i = Imu()
        i.header.stamp, i.header.frame_id = now, "base_link"
        i.orientation = r
        i.angular_velocity.x, i.angular_velocity.y, i.angular_velocity.z = (
            float(u) for u in d.d.qvel[3:6]
        )
        g = R.T @ [0, 0, 9.81]
        i.linear_acceleration.x, i.linear_acceleration.y, i.linear_acceleration.z = map(float, g)
        self.pub["imu"].publish(i)
        if self.outside:  # exact speed and height: a real robot has to estimate these
            b = Odometry()
            b.header.stamp, b.header.frame_id, b.child_frame_id = now, "map", "base_link"
            b.pose.pose.position.z = float(q[2])
            u = b.twist.twist.linear
            u.x, u.y, u.z = map(float, R.T @ d.d.qvel[:3])
            self.pub["state"].publish(b)

    def look(self, now):
        from robodog.vision.rooms import F, H, W

        pic, far = self.rooms.look(self.dog.d.qpos[:19])
        mk = lambda a, e, n: Image(height=H, width=W, encoding=e, step=W * n, data=a.tobytes())
        for k, m in (
            ("image", mk(pic, "rgb8", 3)),
            ("depth", mk(np.minimum(far, 20).astype(np.float32), "32FC1", 4)),
            (
                "info",
                CameraInfo(height=H, width=W, k=[F, 0.0, W / 2, 0.0, F, H / 2, 0.0, 0.0, 1.0]),
            ),
        ):
            m.header.stamp, m.header.frame_id = now, "head_camera"
            self.pub[k].publish(m)


def main():
    rclpy.init()
    n = Dog()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
