// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include "andino_rl_nav2_controller/rl_controller.hpp"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "andino_rl_nav2_controller/costmap_lookup.hpp"
#include "andino_rl_nav2_controller/observation.hpp"
#include "andino_rl_nav2_controller/path_processing.hpp"
#include "andino_rl_nav2_controller/plan_tracker.hpp"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_ros_common/node_utils.hpp"
#include "nav2_util/robot_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr char kModelContract[] = "model must map [1,280] -> [1,2] (costmap-CNN policy)";

std::string defaultModelPath() {
  try {
    return ament_index_cpp::get_package_share_directory("andino_rl_nav2_controller") +
           "/models/policy.pt";
  } catch (const ament_index_cpp::PackageNotFoundError&) {
    return "";
  }
}

bool endsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

void RLController::configure(const nav2::LifecycleNode::WeakPtr& parent, std::string name,
                             nav2::TransformBuffer::SharedPtr tf,
                             std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) {
  auto node = parent.lock();
  if (!node) {
    throw std::runtime_error("RLController: parent lifecycle node expired");
  }
  plugin_name_ = std::move(name);
  logger_ = node->get_logger();
  clock_ = node->get_clock();
  tf_ = std::move(tf);
  costmap_ros_ = std::move(costmap_ros);
  global_frame_ = costmap_ros_->getGlobalFrameID();
  base_frame_ = costmap_ros_->getBaseFrameID();

  using nav2::declare_parameter_if_not_declared;
  const std::string prefix = plugin_name_ + ".";
  declare_parameter_if_not_declared(node, prefix + "model_path",
                                    rclcpp::ParameterValue(defaultModelPath()));
  declare_parameter_if_not_declared(node, prefix + "lookahead_distances",
                                    rclcpp::ParameterValue(std::vector<double>{0.2, 0.4, 0.8}));
  declare_parameter_if_not_declared(node, prefix + "max_linear_vel", rclcpp::ParameterValue(0.2));
  declare_parameter_if_not_declared(node, prefix + "max_angular_vel", rclcpp::ParameterValue(1.0));
  declare_parameter_if_not_declared(node, prefix + "waypoint_norm", rclcpp::ParameterValue(10.0));

  node->get_parameter(prefix + "model_path", model_path_);
  node->get_parameter(prefix + "lookahead_distances", lookahead_distances_);
  node->get_parameter(prefix + "max_linear_vel", max_linear_vel_);
  node->get_parameter(prefix + "max_angular_vel", max_angular_vel_);
  node->get_parameter(prefix + "waypoint_norm", waypoint_norm_);

  validateParameters();
  loadModel();

  RCLCPP_INFO(logger_, "RLController loaded %s (v <= %.2f m/s, w <= %.2f rad/s)",
              model_path_.c_str(), max_linear_vel_, max_angular_vel_);
}

void RLController::validateParameters() const {
  const std::string prefix = "RLController: " + plugin_name_ + ".";
  if (model_path_.empty()) {
    throw std::runtime_error(prefix + "model_path is empty; set it to a TorchScript .pt (" +
                             kModelContract + ")");
  }
  if (endsWith(model_path_, ".zip")) {
    throw std::runtime_error(prefix + "model_path is a .zip checkpoint (" + model_path_ +
                             "); export a TorchScript .pt with andino-export-torchscript. " +
                             kModelContract);
  }
  if (lookahead_distances_.size() != 3) {
    throw std::runtime_error(prefix + "lookahead_distances must have exactly 3 entries, got " +
                             std::to_string(lookahead_distances_.size()));
  }
  if (max_linear_vel_ <= 0.0) {
    throw std::runtime_error(prefix + "max_linear_vel must be > 0");
  }
  if (max_angular_vel_ <= 0.0) {
    throw std::runtime_error(prefix + "max_angular_vel must be > 0");
  }
  if (waypoint_norm_ <= 0.0) {
    throw std::runtime_error(prefix + "waypoint_norm must be > 0");
  }
}

void RLController::loadModel() {
  // A batch-1 forward of this small CNN gains nothing from a thread pool, and the default of one
  // thread per core competes with the rest of the controller server. Inter-op threads are not
  // used: the traced module has no forks.
  at::set_num_threads(1);
  try {
    model_ = torch::jit::load(model_path_, torch::kCPU);
  } catch (const c10::Error& e) {
    throw std::runtime_error("RLController: cannot load TorchScript model " + model_path_ + ": " +
                             e.what_without_backtrace());
  }
  model_.eval();

  std::string detail;
  try {
    torch::NoGradGuard no_grad;
    const auto out = model_.forward({torch::zeros({1, static_cast<int64_t>(kObsDim)})});
    if (!out.isTensor()) {
      detail = "non-tensor output";
    } else if (out.toTensor().sizes() != torch::IntArrayRef({1, 2})) {
      detail = "output shape " + c10::str(out.toTensor().sizes());
    } else if (out.toTensor().scalar_type() != torch::kFloat) {
      detail = "output dtype " + c10::str(out.toTensor().scalar_type()) + ", expected float32";
    } else {
      model_loaded_ = true;
      return;
    }
  } catch (const std::exception& e) {
    detail = e.what();
  }
  throw std::runtime_error("RLController: " + model_path_ + ": " + kModelContract + "; " + detail);
}

void RLController::cleanup() {
  std::lock_guard<std::mutex> lock(mutex_);
  tracker_.reset();
  last_xy_.reset();
  model_ = torch::jit::script::Module();
  model_loaded_ = false;
}

void RLController::activate() {
  reset();
  std::lock_guard<std::mutex> lock(mutex_);
  last_xy_.reset();
}

void RLController::deactivate() {}

void RLController::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  tracker_.reset();
}

void RLController::newPathReceived(const nav_msgs::msg::Path& path) {
  const bool needs_transform =
      !path.header.frame_id.empty() && path.header.frame_id != global_frame_;
  std::vector<Point2> raw;
  raw.reserve(path.poses.size());
  double goal_yaw = 0.0;
  for (const auto& p : path.poses) {
    geometry_msgs::msg::PoseStamped pose = p;
    if (needs_transform) {
      geometry_msgs::msg::PoseStamped in = p;
      in.header = path.header;
      if (!nav2_util::transformPoseInTargetFrame(in, pose, *tf_, global_frame_)) {
        RCLCPP_WARN(logger_, "RLController: cannot transform plan %s -> %s; keeping previous plan",
                    path.header.frame_id.c_str(), global_frame_.c_str());
        return;
      }
    }
    raw.push_back({pose.pose.position.x, pose.pose.position.y});
    goal_yaw = tf2::getYaw(pose.pose.orientation);
  }
  auto processed = processPath(raw);
  if (processed.empty()) {
    RCLCPP_WARN(logger_, "RLController: empty plan; keeping previous plan");
    return;
  }

  std::optional<Point2> robot_xy;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    robot_xy = last_xy_;
  }
  if (!robot_xy) {
    // No tick yet (first goal after activate): tf only, no costmap mutex involved.
    geometry_msgs::msg::PoseStamped robot_pose;
    if (costmap_ros_->getRobotPose(robot_pose)) {
      robot_xy = Point2{robot_pose.pose.position.x, robot_pose.pose.position.y};
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  tracker_.onNewPlan(std::move(processed), goal_yaw, robot_xy);
}

void RLController::setSpeedLimit(const double& speed_limit, const bool& percentage) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (speed_limit <= 0.0) {
    speed_scale_ = 1.0;
  } else if (percentage) {
    speed_scale_ = std::clamp(speed_limit / 100.0, 0.0, 1.0);
  } else {
    speed_scale_ = std::clamp(speed_limit / max_linear_vel_, 0.0, 1.0);
  }
}

geometry_msgs::msg::TwistStamped RLController::computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped& pose, const geometry_msgs::msg::Twist& velocity,
    nav2_core::GoalChecker* /*goal_checker*/,
    const nav_msgs::msg::Path& /*transformed_global_plan*/,
    const geometry_msgs::msg::PoseStamped& /*global_goal*/) {
  geometry_msgs::msg::TwistStamped cmd;
  cmd.header.stamp = clock_->now();
  cmd.header.frame_id = base_frame_;
  if (!model_loaded_) {
    return cmd;
  }

  geometry_msgs::msg::PoseStamped pose_global = pose;
  if (!pose.header.frame_id.empty() && pose.header.frame_id != global_frame_ &&
      !nav2_util::transformPoseInTargetFrame(pose, pose_global, *tf_, global_frame_)) {
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "RLController: cannot transform pose %s -> %s",
                         pose.header.frame_id.c_str(), global_frame_.c_str());
    return cmd;
  }
  const double x = pose_global.pose.position.x;
  const double y = pose_global.pose.position.y;
  const double yaw = tf2::getYaw(pose_global.pose.orientation);

  auto obs = torch::empty({1, static_cast<int64_t>(kObsDim)}, torch::kFloat32);
  float* obs_data = obs.data_ptr<float>();
  const auto v_norm =
      normalizeVelocity(velocity.linear.x, velocity.angular.z, max_linear_vel_, max_angular_vel_);
  double speed_scale = 1.0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    last_xy_ = Point2{x, y};
    if (!tracker_.hasPath()) {
      return cmd;
    }
    tracker_.advanceProgress(projectOnPath(tracker_.path(), x, y).seg_idx);
    // The histories are committed only after a successful inference, so they cannot drift apart.
    auto vel_hist = tracker_.velHist();
    pushHistory(vel_hist, v_norm);
    StateInput in{tracker_.path(),
                  x,
                  y,
                  yaw,
                  tracker_.goalYaw(),
                  tracker_.progressIdx(),
                  vel_hist,
                  tracker_.actHist(),
                  lookahead_distances_,
                  waypoint_norm_};
    const auto state = buildState(in);
    std::copy(state.begin(), state.end(), obs_data);
    speed_scale = speed_scale_;
  }
  {
    auto* costmap = costmap_ros_->getCostmap();
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*costmap->getMutex());
    const auto patch = samplePatch(costmapLookup(*costmap), x, y, yaw);
    std::copy(patch.begin(), patch.end(), obs_data + kStateDim);
  }

  std::array<float, 2> action{};
  try {
    torch::NoGradGuard no_grad;
    const auto out = model_.forward({obs}).toTensor().contiguous();
    if (out.sizes() != torch::IntArrayRef({1, 2}) || out.scalar_type() != torch::kFloat) {
      throw std::runtime_error("unexpected policy output " + c10::str(out.sizes()));
    }
    const auto acc = out.accessor<float, 2>();
    action = {acc[0][0], acc[0][1]};
  } catch (const std::exception& e) {
    throw nav2_core::ControllerException(std::string("RLController: inference failed: ") +
                                         e.what());
  }
  if (!std::isfinite(action[0]) || !std::isfinite(action[1])) {
    throw nav2_core::ControllerException("RLController: policy returned a non-finite action");
  }
  action = {std::clamp(action[0], -1.0F, 1.0F), std::clamp(action[1], -1.0F, 1.0F)};
  const auto a_v = static_cast<float>(action[0] * speed_scale);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    tracker_.pushVelocity(v_norm[0], v_norm[1]);
    tracker_.pushAction(a_v, action[1]);
  }

  cmd.twist.linear.x = static_cast<double>(a_v) * max_linear_vel_;
  cmd.twist.angular.z = static_cast<double>(action[1]) * max_angular_vel_;
  return cmd;
}

}  // namespace andino_rl_nav2_controller

PLUGINLIB_EXPORT_CLASS(andino_rl_nav2_controller::RLController, nav2_core::Controller)
