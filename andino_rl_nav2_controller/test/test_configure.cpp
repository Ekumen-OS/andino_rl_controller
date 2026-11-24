// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <torch/script.h>
#include <unistd.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "andino_rl_nav2_controller/rl_controller.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "tf2_ros/buffer.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr char kPlugin[] = "FollowPath";

class ConfigureTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  void SetUp() override {
    node_ = std::make_shared<rclcpp_lifecycle::LifecycleNode>("controller_server");
    costmap_ = std::make_shared<nav2_costmap_2d::Costmap2DROS>("local_costmap");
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

  template <typename T>
  void setParam(const std::string& name, const T& value) {
    node_->declare_parameter(std::string(kPlugin) + "." + name, rclcpp::ParameterValue(value));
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

  rclcpp_lifecycle::LifecycleNode::SharedPtr node_;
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

}  // namespace
}  // namespace andino_rl_nav2_controller
