// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <torch/script.h>
#include <unistd.h>

#include <array>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "andino_rl_nav2_controller/rl_controller.hpp"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_ros_common/lifecycle_node.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2_ros/buffer.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr char kPlugin[] = "FollowPath";

class ConfigureTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  void SetUp() override {
    node_ = std::make_shared<nav2::LifecycleNode>("controller_server");
    // Costmap2DROS declares its parameters on configure(), so the empty layer lists are passed
    // as overrides.
    const auto options = rclcpp::NodeOptions().parameter_overrides(
        {rclcpp::Parameter("plugins", std::vector<std::string>{}),
         rclcpp::Parameter("filters", std::vector<std::string>{})});
    costmap_ =
        std::make_shared<nav2_costmap_2d::Costmap2DROS>("local_costmap", "/", false, options);
    tf_ = std::make_shared<tf2_ros::Buffer>(node_->get_clock());
  }

  void TearDown() override {
    for (const auto& path : saved_models_) {
      std::filesystem::remove(path);
    }
  }

  // Saves a TorchScript module computing x @ zeros(in_dim, out_dim), optionally cast with
  // `.<cast>()`.
  std::string saveModel(int in_dim, int out_dim, const std::string& cast = "") {
    torch::jit::Module m("m");
    m.define("def forward(self, x):\n  return torch.matmul(x, torch.zeros(" +
             std::to_string(in_dim) + ", " + std::to_string(out_dim) + "))" +
             (cast.empty() ? "" : "." + cast + "()") + "\n");
    const auto path = std::filesystem::temp_directory_path() /
                      ("andino_rl_policy_" + std::to_string(::getpid()) + "_" +
                       std::to_string(in_dim) + "x" + std::to_string(out_dim) + cast + ".pt");
    m.save(path.string());
    saved_models_.push_back(path);
    return path.string();
  }

  // Saves a module with the given TorchScript forward body (input `x`, shape [1, 280]).
  std::string saveScript(const std::string& name, const std::string& body) {
    torch::jit::Module m("m");
    m.define("def forward(self, x):\n  " + body + "\n");
    const auto path = std::filesystem::temp_directory_path() /
                      ("andino_rl_policy_" + std::to_string(::getpid()) + "_" + name + ".pt");
    m.save(path.string());
    saved_models_.push_back(path);
    return path.string();
  }

  static nav_msgs::msg::Path pathOf(const std::vector<std::array<double, 2>>& pts) {
    nav_msgs::msg::Path path;
    for (const auto& p : pts) {
      geometry_msgs::msg::PoseStamped pose;
      pose.pose.position.x = p[0];
      pose.pose.position.y = p[1];
      pose.pose.orientation.w = 1.0;
      path.poses.push_back(pose);
    }
    return path;
  }

  static geometry_msgs::msg::PoseStamped poseAt(double x, double y) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = x;
    pose.pose.position.y = y;
    pose.pose.orientation.w = 1.0;
    return pose;
  }

  template <typename T>
  void setParam(const std::string& name, const T& value) {
    node_->declare_parameter(std::string(kPlugin) + "." + name, rclcpp::ParameterValue(value));
  }

  // Brings the costmap up with no layers (a 10 x 10 m free grid) so ticks can sample a patch.
  void configureCostmap() { costmap_->configure(); }

  // One controller tick from (x, y) with zero velocity.
  geometry_msgs::msg::TwistStamped cmdAt(
      double x, double y, const nav_msgs::msg::Path& plan = nav_msgs::msg::Path(),
      const geometry_msgs::msg::PoseStamped& goal = geometry_msgs::msg::PoseStamped()) {
    return controller_.computeVelocityCommands(poseAt(x, y), {}, nullptr, plan, goal);
  }

  void configure() { controller_.configure(node_, kPlugin, tf_, costmap_); }

  void expectConfigureThrows(const std::vector<std::string>& fragments) {
    try {
      configure();
      FAIL() << "configure() did not throw";
    } catch (const std::runtime_error& e) {
      const std::string what = e.what();
      for (const auto& fragment : fragments) {
        EXPECT_NE(what.find(fragment), std::string::npos)
            << "'" << fragment << "' not in: " << what;
      }
    }
  }

  nav2::LifecycleNode::SharedPtr node_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  RLController controller_;
  std::vector<std::filesystem::path> saved_models_;
};

TEST_F(ConfigureTest, RejectsZipCheckpoint) {
  setParam("model_path", std::string("/tmp/final.zip"));
  expectConfigureThrows({".zip", "[1,280] -> [1,2]"});
}

TEST_F(ConfigureTest, RejectsModelWithOtherInputDim) {
  setParam("model_path", saveModel(24, 2));
  expectConfigureThrows({"[1,280] -> [1,2]"});
}

TEST_F(ConfigureTest, RejectsModelWithOtherOutputShape) {
  setParam("model_path", saveModel(280, 3));
  expectConfigureThrows({"[1,280] -> [1,2]"});
}

TEST_F(ConfigureTest, RejectsNonFloatOutput) {
  setParam("model_path", saveModel(280, 2, "double"));
  expectConfigureThrows({"[1,280] -> [1,2]", "dtype"});
}

TEST_F(ConfigureTest, RejectsMissingModel) {
  setParam("model_path", std::string("/nonexistent/policy.pt"));
  expectConfigureThrows({"/nonexistent/policy.pt"});
}

TEST_F(ConfigureTest, RejectsWrongLookaheadCount) {
  setParam("model_path", saveModel(280, 2));
  setParam("lookahead_distances", std::vector<double>{0.2, 0.4});
  expectConfigureThrows({"lookahead_distances"});
}

TEST_F(ConfigureTest, RejectsZeroLinearVelocity) {
  setParam("model_path", saveModel(280, 2));
  setParam("max_linear_vel", 0.0);
  expectConfigureThrows({"max_linear_vel"});
}

TEST_F(ConfigureTest, RejectsNegativeAngularVelocity) {
  setParam("model_path", saveModel(280, 2));
  setParam("max_angular_vel", -1.0);
  expectConfigureThrows({"max_angular_vel"});
}

TEST_F(ConfigureTest, AcceptsCostmapCnnPolicy) {
  setParam("model_path", saveModel(280, 2));
  EXPECT_NO_THROW(configure());
  controller_.cleanup();
}

TEST_F(ConfigureTest, NonFiniteActionThrowsControllerException) {
  setParam("model_path", saveScript("nan", "return torch.zeros(1, 2) / torch.zeros(1, 2)"));
  configureCostmap();
  configure();
  controller_.newPathReceived(pathOf({{0.0, 0.0}, {2.0, 0.0}}));
  EXPECT_THROW(cmdAt(0.0, 0.0), nav2_core::ControllerException);
  controller_.cleanup();
}

TEST_F(ConfigureTest, SpeedScaledActionIsPushedToHistory) {
  setParam("model_path", saveScript("echo", "return x[:, 18:20] + 0.5"));
  configureCostmap();
  configure();
  controller_.newPathReceived(pathOf({{0.0, 0.0}, {2.0, 0.0}}));
  controller_.setSpeedLimit(50.0, true);
  const auto first = cmdAt(0.0, 0.0);
  EXPECT_NEAR(first.twist.linear.x, 0.5 * 0.5 * 0.2, 1e-6);
  const auto second = cmdAt(0.0, 0.0);
  // History holds the sent 0.25 (not the raw 0.5): (0.25 + 0.5) * 0.5 * 0.2.
  EXPECT_NEAR(second.twist.linear.x, 0.75 * 0.5 * 0.2, 1e-6);
  controller_.cleanup();
}

TEST_F(ConfigureTest, ResetThenSinglePosePlanStillDrives) {
  setParam("model_path", saveScript("const", "return torch.zeros(1, 2) + 0.5"));
  configureCostmap();
  configure();
  controller_.newPathReceived(pathOf({{0.0, 0.0}, {2.0, 0.0}}));
  cmdAt(2.0, 0.0);
  controller_.reset();
  controller_.newPathReceived(pathOf({{2.0, 0.0}}));
  const auto cmd = cmdAt(2.0, 0.0);
  EXPECT_NEAR(cmd.twist.linear.x, 0.5 * 0.2, 1e-6);
  controller_.cleanup();
}

TEST_F(ConfigureTest, CommandIgnoresTransformedPlanAndGlobalGoal) {
  setParam("model_path",
           saveScript("obs", "return torch.tanh(x[:, 0:2] + x.sum(dim=1, keepdim=True) * 0.01)"));
  configureCostmap();
  configure();
  const auto raw = pathOf({{0.0, 0.0}, {1.0, 0.5}, {2.0, 0.5}});
  const auto tick = [&](const nav_msgs::msg::Path& plan,
                        const geometry_msgs::msg::PoseStamped& goal) {
    controller_.reset();
    controller_.newPathReceived(raw);
    return cmdAt(0.1, 0.0, plan, goal);
  };
  const auto base = tick(nav_msgs::msg::Path(), geometry_msgs::msg::PoseStamped());
  const auto other = tick(pathOf({{5.0, 5.0}, {6.0, 7.0}}), poseAt(9.0, -3.0));
  EXPECT_NE(base.twist.linear.x, 0.0);
  EXPECT_EQ(base.twist.linear.x, other.twist.linear.x);
  EXPECT_EQ(base.twist.angular.z, other.twist.angular.z);
  controller_.cleanup();
}

}  // namespace
}  // namespace andino_rl_nav2_controller
