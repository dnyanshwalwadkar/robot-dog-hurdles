// The C++ brain must give the same answers as the Python one. The examples are 6 seconds of a real
// walk with changing orders, written by  python -m robodog.tools.export_cpp
#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

#include "robodog_brain/policy.hpp"

namespace
{

struct Example
{
  robodog::RobotState state;
  robodog::Command wanted;
  robodog::Joints targets;
};

std::vector<Example> load()
{
  std::ifstream f(EXAMPLES, std::ios::binary);
  std::vector<Example> out;
  double v[51];
  while (f.read(reinterpret_cast<char *>(v), sizeof(v))) {
    Example e;
    e.state.time = v[0];
    e.state.height = v[1];
    e.state.orientation = Eigen::Quaterniond(v[2], v[3], v[4], v[5]);
    e.state.velocity = Eigen::Map<Eigen::Vector3d>(v + 6);
    e.state.rotation = Eigen::Map<Eigen::Vector3d>(v + 9);
    e.state.angles = Eigen::Map<robodog::Joints>(v + 12);
    e.state.speeds = Eigen::Map<robodog::Joints>(v + 24);
    e.wanted = Eigen::Map<Eigen::Vector3d>(v + 36);
    e.targets = Eigen::Map<robodog::Joints>(v + 39);
    out.push_back(e);
  }
  return out;
}

}  // namespace

TEST(WalkingPolicy, GivesTheSameAnswersAsPython)
{
  const auto examples = load();
  ASSERT_EQ(examples.size(), 300U);
  robodog::WalkingPolicy brain(WEIGHTS);
  double worst = 0.0;
  for (const auto & e : examples) {
    worst = std::max(worst, (brain.step(e.state, e.wanted) - e.targets).cwiseAbs().maxCoeff());
  }
  std::printf("Largest difference: %.2g rad\n", worst);
  EXPECT_LT(worst, 1e-4);
}

TEST(WalkingPolicy, StartsAgainAfterReset)
{
  const auto examples = load();
  robodog::WalkingPolicy brain(WEIGHTS);
  const auto first = brain.step(examples[0].state, examples[0].wanted);
  for (const auto & e : examples) {brain.step(e.state, e.wanted);}
  brain.reset();
  EXPECT_TRUE(first.isApprox(brain.step(examples[0].state, examples[0].wanted)));
}

TEST(WalkingPolicy, RefusesFilesThatAreNotABrain)
{
  EXPECT_THROW(robodog::WalkingPolicy("/no/such/file"), std::runtime_error);
  EXPECT_THROW(robodog::WalkingPolicy{EXAMPLES}, std::runtime_error);
}

TEST(WalkingPolicy, IsQuickEnough)
{
  const auto examples = load();
  robodog::WalkingPolicy brain(WEIGHTS);
  const auto begin = std::chrono::steady_clock::now();
  for (int k = 0; k < 10; ++k) {
    for (const auto & e : examples) {brain.step(e.state, e.wanted);}
  }
  const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - begin;
  const double each = took.count() / (10.0 * static_cast<double>(examples.size()));
  std::printf("One decision: %.1f microseconds\n", each);
  EXPECT_LT(each, 2000.0);  // a tenth of the 20 ms between decisions, also on a slow computer
}
