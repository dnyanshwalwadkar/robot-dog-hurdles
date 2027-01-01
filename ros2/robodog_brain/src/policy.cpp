#include "robodog_brain/policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace robodog
{
namespace
{

constexpr double kStandingHeight = 0.30;  // m
constexpr double kStepsPerSecond = 2.0;   // rhythm of each leg
constexpr int kGroundPoints = 48;
const Eigen::Vector3d kEase{0.05, 0.03, 0.10};  // largest change of the command in one step

template<typename T>
T read(std::ifstream & file)
{
  T value;
  if (!file.read(reinterpret_cast<char *>(&value), sizeof(T))) {
    throw std::runtime_error("The weights file ends too early");
  }
  return value;
}

}  // namespace

Network::Network(const std::string & path)
{
  std::ifstream file(path, std::ios::binary);
  if (!file) {throw std::runtime_error("Cannot open " + path);}
  if (read<uint32_t>(file) != 0x474F4452) {  // "RDOG"
    throw std::runtime_error(path + " is not a robodog weights file");
  }
  const auto layers = read<uint32_t>(file);
  if (layers == 0 || layers > 16) {throw std::runtime_error("Unlikely number of layers");}
  for (uint32_t i = 0; i < layers; ++i) {
    const auto rows = read<uint32_t>(file), cols = read<uint32_t>(file);
    if (rows == 0 || cols == 0 || rows > 4096 || cols > 4096 ||
      (i > 0 && cols != static_cast<uint32_t>(weights_.back().rows())))
    {
      throw std::runtime_error("The layers do not fit together");
    }
    auto & w = weights_.emplace_back(rows, cols);
    auto & b = biases_.emplace_back(rows);
    file.read(reinterpret_cast<char *>(w.data()), w.size() * sizeof(float));
    file.read(reinterpret_cast<char *>(b.data()), b.size() * sizeof(float));
    if (!file) {throw std::runtime_error("The weights file ends too early");}
    values_.emplace_back(rows);
  }
}

const Eigen::VectorXf & Network::run(const Eigen::Ref<const Eigen::VectorXf> & input)
{
  for (size_t i = 0; i < weights_.size(); ++i) {
    if (i == 0) {
      values_[i].noalias() = weights_[i] * input;
    } else {
      values_[i].noalias() = weights_[i] * values_[i - 1];
    }
    values_[i] += biases_[i];
    if (i + 1 < weights_.size()) {
      for (float & x : values_[i]) {x = x > 0.0F ? x : std::expm1(x);}  // ELU
    }
  }
  return values_.back();
}

WalkingPolicy::WalkingPolicy(const std::string & path)
: network_(path)
{
  if (network_.inputs() != kSenses || network_.outputs() != kJoints) {
    throw std::runtime_error("This brain has the wrong number of inputs or outputs");
  }
}

void WalkingPolicy::reset()
{
  last_.setZero();
  command_.setZero();
}

Joints WalkingPolicy::standing()
{
  Joints q;
  for (int leg = 0; leg < 4; ++leg) {q.segment<3>(3 * leg) << 0.0, 0.9, -1.8;}
  return q;
}

Senses WalkingPolicy::sense(
  const RobotState & s, const Eigen::Matrix<float, kJoints, 1> & last, const Command & command)
{
  Senses x;
  const Eigen::Vector3d up = s.orientation.normalized().toRotationMatrix().row(2);
  const double beat = 2.0 * M_PI * kStepsPerSecond * s.time;
  const double ground = std::clamp(s.height - kStandingHeight, -1.0, 1.0) * 5.0;  // a flat floor
  x.segment<3>(0) = (s.velocity * 2.0).cast<float>();
  x.segment<3>(3) = (s.rotation * 0.25).cast<float>();
  x.segment<3>(6) = up.cast<float>();
  x.segment<2>(9).setZero();  // heading and place in the lane: not used for steering
  x.segment<12>(11) = (s.angles - standing()).cast<float>();
  x.segment<12>(23) = (s.speeds * 0.05).cast<float>();
  x.segment<12>(35) = last;
  x(47) = static_cast<float>(std::sin(beat));
  x(48) = static_cast<float>(std::cos(beat));
  x.segment<kGroundPoints>(49).setConstant(static_cast<float>(ground));
  x.segment<8>(97).setZero();
  x.segment<3>(97) = command.cast<float>();
  x(100) = command.cwiseAbs().sum() < 0.05 ? 1.0F : 0.0F;  // "stand still"
  return x;
}

Joints WalkingPolicy::step(const RobotState & state, const Command & wanted)
{
  command_ += (wanted - command_).cwiseMax(-kEase).cwiseMin(kEase);
  last_ = network_.run(sense(state, last_, command_)).cwiseMax(-5.0F).cwiseMin(5.0F);
  Joints targets = standing();
  for (int i = 0; i < kJoints; ++i) {
    targets(i) += (i % 3 == 0 ? 0.20 : 0.45) * static_cast<double>(last_(i));
  }
  return targets;
}

}  // namespace robodog
