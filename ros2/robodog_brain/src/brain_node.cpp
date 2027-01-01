// The walking brain as a ROS 2 node.
//
// Listens to   /joint_states       angles and speeds of the 12 joints
//              /imu                tilt and rotation rate
//              /body_state         body velocity and height. The simulator knows them. A real robot
//                                  has to estimate them from its legs and IMU
//              /cmd_vel            how to walk
// Publishes    /joint_targets      50 times a second, one answer to each complete set of senses
//
// The three senses belong together when they carry the same time stamp.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robodog_brain/policy.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

using geometry_msgs::msg::Twist;
using nav_msgs::msg::Odometry;
using sensor_msgs::msg::Imu;
using sensor_msgs::msg::JointState;

namespace robodog
{

class BrainNode : public rclcpp::Node
{
public:
  BrainNode()
  : Node("brain"),
    policy_(declare_parameter<std::string>("weights")),
    patience_(declare_parameter<double>("command_timeout", 0.6)),
    fall_angle_(declare_parameter<double>("fall_angle", 1.0))
  {
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
    targets_ = create_publisher<JointState>("joint_targets", qos);
    answer_.name.reserve(kJoints);
    answer_.position.resize(kJoints);
    joints_sub_ = create_subscription<JointState>(
      "joint_states", qos, [this](JointState::ConstSharedPtr m) {joints_ = m; think();});
    imu_sub_ = create_subscription<Imu>(
      "imu", qos, [this](Imu::ConstSharedPtr m) {imu_ = m; think();});
    body_sub_ = create_subscription<Odometry>(
      "body_state", qos, [this](Odometry::ConstSharedPtr m) {body_ = m; think();});
    command_sub_ = create_subscription<Twist>(
      "cmd_vel", 10, [this](Twist::ConstSharedPtr m) {
        command_ << std::clamp(m->linear.x, -0.6, 1.0), std::clamp(m->linear.y, -0.4, 0.4),
          std::clamp(m->angular.z, -1.2, 1.2);
        command_time_ = time_;
      });
    RCLCPP_INFO(get_logger(), "The C++ brain is ready");
  }

private:
  void think()
  {
    if (!joints_ || !imu_ || !body_) {return;}
    const auto & stamp = joints_->header.stamp;
    if (stamp != imu_->header.stamp || stamp != body_->header.stamp) {return;}
    const auto begin = std::chrono::steady_clock::now();
    const double now = rclcpp::Time(stamp).seconds();
    if (now + 1.0 < time_) {  // the simulation started again
      policy_.reset();
      command_time_ = -1e9;
      fallen_ = false;
    }
    time_ = now;

    RobotState s;
    if (!read_senses(s)) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Broken sensor message, ignored");
      return;
    }
    const Eigen::Vector3d up = s.orientation.toRotationMatrix().row(2);
    if (!fallen_ && std::acos(std::clamp(up.z(), -1.0, 1.0)) > fall_angle_) {
      fallen_ = true;
      RCLCPP_ERROR(get_logger(), "The robot has fallen: the motors get no more orders");
    }
    if (fallen_) {return;}

    const bool fresh = now - command_time_ < patience_;  // nobody is steering: stand still
    const Joints targets = policy_.step(s, fresh ? command_ : Command(Command::Zero()));
    answer_.header.stamp = stamp;
    answer_.name = joints_->name;
    std::copy(targets.data(), targets.data() + kJoints, answer_.position.begin());
    targets_->publish(answer_);
    measure(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin));
  }

  bool read_senses(RobotState & s) const
  {
    if (joints_->position.size() != kJoints || joints_->velocity.size() != kJoints) {return false;}
    s.time = time_ + kStep;
    s.height = body_->pose.pose.position.z;
    const auto & v = body_->twist.twist.linear;
    s.velocity << v.x, v.y, v.z;
    const auto & q = imu_->orientation;
    s.orientation = Eigen::Quaterniond(q.w, q.x, q.y, q.z);
    const auto & w = imu_->angular_velocity;
    s.rotation << w.x, w.y, w.z;
    s.angles = Eigen::Map<const Joints>(joints_->position.data());
    s.speeds = Eigen::Map<const Joints>(joints_->velocity.data());
    if (s.orientation.norm() < 0.5) {return false;}
    s.orientation.normalize();
    return std::isfinite(s.height) && s.velocity.allFinite() && s.rotation.allFinite() &&
           s.angles.allFinite() && s.speeds.allFinite();
  }

  void measure(std::chrono::duration<double, std::micro> took)
  {
    times_[count_++] = took.count();
    if (count_ < times_.size()) {return;}
    std::sort(times_.begin(), times_.end());
    RCLCPP_INFO(
      get_logger(), "%zu decisions: %.0f microseconds typically, %.0f in the slowest 1%%",
      count_, times_[count_ / 2], times_[count_ * 99 / 100]);
    count_ = 0;
  }

  WalkingPolicy policy_;
  double patience_, fall_angle_, time_ = 0.0, command_time_ = -1e9;
  bool fallen_ = false;
  Command command_ = Command::Zero();
  JointState::ConstSharedPtr joints_;
  Imu::ConstSharedPtr imu_;
  Odometry::ConstSharedPtr body_;
  JointState answer_;
  std::array<double, 1000> times_{};
  size_t count_ = 0;
  rclcpp::Publisher<JointState>::SharedPtr targets_;
  rclcpp::Subscription<JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr body_sub_;
  rclcpp::Subscription<Twist>::SharedPtr command_sub_;
};

}  // namespace robodog

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<robodog::BrainNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("brain"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
