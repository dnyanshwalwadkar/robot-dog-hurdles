// The trained walking brain, without any ROS: what the robot senses goes in, joint targets come out.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <string>
#include <vector>

namespace robodog
{

constexpr int kJoints = 12;
constexpr int kSenses = 105;
constexpr double kStep = 0.02;  // seconds between decisions

using Joints = Eigen::Matrix<double, kJoints, 1>;
using Senses = Eigen::Matrix<float, kSenses, 1>;

/// Everything the brain needs to know about the robot at one moment.
struct RobotState
{
  double time = 0.0;                    // s, drives the rhythm of the steps
  double height = 0.0;                  // m, body above the floor
  Eigen::Quaterniond orientation{1, 0, 0, 0};
  Eigen::Vector3d velocity{0, 0, 0};    // m/s, in the robot's own frame
  Eigen::Vector3d rotation{0, 0, 0};    // rad/s, in the robot's own frame
  Joints angles = Joints::Zero();       // rad: hip, thigh, knee of FL, FR, RL, RR
  Joints speeds = Joints::Zero();       // rad/s
};

/// Forward, sideways (m/s) and turning speed (rad/s).
using Command = Eigen::Vector3d;

/// Fully connected network with ELU between the layers. No memory is allocated after loading.
class Network
{
public:
  explicit Network(const std::string & path);
  const Eigen::VectorXf & run(const Eigen::Ref<const Eigen::VectorXf> & input);
  int inputs() const {return static_cast<int>(weights_.front().cols());}
  int outputs() const {return static_cast<int>(weights_.back().rows());}

private:
  std::vector<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> weights_;
  std::vector<Eigen::VectorXf> biases_, values_;
};

/// The steering brain: remembers its last decision and eases into new commands.
class WalkingPolicy
{
public:
  explicit WalkingPolicy(const std::string & path);

  /// One decision. Call it once every 20 ms. Returns the 12 joint targets in rad.
  Joints step(const RobotState & state, const Command & wanted);
  void reset();

  static Joints standing();
  static Senses sense(
    const RobotState & state, const Eigen::Matrix<float, kJoints, 1> & last, const Command & command);

private:
  Network network_;
  Eigen::Matrix<float, kJoints, 1> last_ = Eigen::Matrix<float, kJoints, 1>::Zero();
  Command command_ = Command::Zero();
};

}  // namespace robodog
