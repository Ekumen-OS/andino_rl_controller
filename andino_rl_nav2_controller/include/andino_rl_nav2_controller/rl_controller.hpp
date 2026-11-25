// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <torch/script.h>

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "andino_rl_nav2_controller/constants.hpp"
#include "andino_rl_nav2_controller/plan_tracker.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav2_core/controller.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_ros_common/lifecycle_node.hpp"
#include "nav2_ros_common/tf2_factories.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"

namespace andino_rl_nav2_controller {

/// Nav2 controller that runs a TorchScript costmap-CNN SAC policy ([1, 280] -> [1, 2]).
class RLController : public nav2_core::Controller {
 public:
  RLController() = default;
  ~RLController() override = default;

  void configure(const nav2::LifecycleNode::WeakPtr& parent, std::string name,
                 nav2::TransformBuffer::SharedPtr tf,
                 std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;
  void cleanup() override;
  void activate() override;
  void deactivate() override;
  void reset() override;

  geometry_msgs::msg::TwistStamped computeVelocityCommands(
      const geometry_msgs::msg::PoseStamped& pose, const geometry_msgs::msg::Twist& velocity,
      nav2_core::GoalChecker* goal_checker, const nav_msgs::msg::Path& transformed_global_plan,
      const geometry_msgs::msg::PoseStamped& global_goal) override;
  // The policy was trained on the raw planner path, so the plan is processed here and the
  // controller server's transformed plan is not used.
  void newPathReceived(const nav_msgs::msg::Path& raw_global_path) override;
  void setSpeedLimit(const double& speed_limit, const bool& percentage) override;

 private:
  void validateParameters() const;
  void loadModel();

  rclcpp::Logger logger_{rclcpp::get_logger("RLController")};
  rclcpp::Clock::SharedPtr clock_;
  std::string plugin_name_;
  nav2::TransformBuffer::SharedPtr tf_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  std::string global_frame_;
  std::string base_frame_;

  std::string model_path_;
  std::vector<double> lookahead_distances_;
  double max_linear_vel_{0.2};
  double max_angular_vel_{1.0};
  double waypoint_norm_{10.0};

  // Guards the three members below; newPathReceived()/setSpeedLimit()/reset() run on other threads
  // than computeVelocityCommands(). Never held during inference or together with the costmap mutex.
  std::mutex mutex_;
  PlanTracker tracker_;
  std::optional<Point2> last_xy_;
  double speed_scale_{1.0};

  torch::jit::script::Module model_;
  bool model_loaded_{false};
};

}  // namespace andino_rl_nav2_controller
