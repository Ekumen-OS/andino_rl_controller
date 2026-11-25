# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.16)
project(andino_rl_nav2_controller LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_core REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_ros_common REQUIRED)
find_package(nav2_util REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# libtorch discovery, in order:
#   1) -DTORCH_CMAKE_PREFIX=<libtorch>/share/cmake
#   2) the TORCH_CMAKE_PREFIX environment variable (set in the dev image)
#   3) python3 -c "import torch.utils; print(torch.utils.cmake_prefix_path)"
if(NOT DEFINED TORCH_CMAKE_PREFIX AND DEFINED ENV{TORCH_CMAKE_PREFIX})
  set(TORCH_CMAKE_PREFIX "$ENV{TORCH_CMAKE_PREFIX}")
endif()
if(NOT DEFINED TORCH_CMAKE_PREFIX)
  execute_process(
    COMMAND python3 -c "import torch.utils; print(torch.utils.cmake_prefix_path, end='')"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    RESULT_VARIABLE _torch_rc
    ERROR_QUIET
  )
  if(NOT _torch_rc EQUAL 0)
    message(FATAL_ERROR
      "Could not locate libtorch. Pass -DTORCH_CMAKE_PREFIX=<libtorch>/share/cmake, set the "
      "TORCH_CMAKE_PREFIX environment variable, or install PyTorch for python3.")
  endif()
endif()
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")

# PyTorch's exported CMake config references `torch::cudart`, normally created by
# find_package(CUDAToolkit). Inference runs on the CPU, so an empty stub lets find_package(Torch)
# succeed without the CUDA toolkit.
if(NOT TARGET torch::cudart)
  add_library(torch::cudart INTERFACE IMPORTED)
endif()

# The PyTorch wheels link kineto into libtorch_cpu; resolving it there keeps TorchConfig from
# warning about a missing libkineto.
find_library(kineto_LIBRARY NAMES kineto torch_cpu
  PATHS "${TORCH_CMAKE_PREFIX}/../../lib" NO_DEFAULT_PATH)

find_package(Torch REQUIRED)

# Observation math without ROS or torch, linked into the plugin and the parity tests.
add_library(${PROJECT_NAME}_core STATIC src/path_processing.cpp src/observation.cpp
  src/plan_tracker.cpp)
set_target_properties(${PROJECT_NAME}_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
# No FMA contraction, so results match the training env bit for bit on aarch64 too.
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(${PROJECT_NAME}_core PRIVATE -ffp-contract=off)
endif()
target_include_directories(${PROJECT_NAME}_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

add_library(${PROJECT_NAME} SHARED src/costmap_lookup.cpp src/rl_controller.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(${PROJECT_NAME}
  ${PROJECT_NAME}_core
  "${TORCH_LIBRARIES}"
  ament_index_cpp::ament_index_cpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  nav2_core::nav2_core
  nav2_costmap_2d::nav2_costmap_2d_core
  nav2_ros_common::nav2_ros_common
  nav2_util::nav2_util_core
  pluginlib::pluginlib
  rclcpp::rclcpp
  rclcpp_lifecycle::rclcpp_lifecycle
  tf2::tf2
  tf2_geometry_msgs::tf2_geometry_msgs
  tf2_ros::tf2_ros)
# libtorch is not on the loader path; keep its location in the installed plugin's RPATH.
get_filename_component(_torch_lib_dir "${TORCH_LIBRARY}" DIRECTORY)
set_target_properties(${PROJECT_NAME} PROPERTIES INSTALL_RPATH "${_torch_lib_dir}")

pluginlib_export_plugin_description_file(nav2_core plugin_description.xml)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(DIRECTORY models DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)
  # cpplint is too noisy about torch's C-style casts; clang-format (pre-commit) replaces
  # uncrustify.
  set(ament_cmake_cpplint_FOUND TRUE)
  set(ament_cmake_uncrustify_FOUND TRUE)
  # ament_copyright does not recognize SPDX identifiers; test/check_spdx_header.cmake checks
  # the same header instead.
  set(ament_cmake_copyright_FOUND TRUE)
  # cppcheck does not know gtest's TEST macros.
  file(GLOB ament_cmake_cppcheck_ADDITIONAL_EXCLUDE RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    test/test_*.cpp)
  ament_lint_auto_find_test_dependencies()

  ament_add_test(spdx_header
    GENERATE_RESULT_FOR_RETURN_CODE_ZERO
    COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_CURRENT_SOURCE_DIR}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/test/check_spdx_header.cmake)

  set(_test_data_dir "TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/test/data\"")

  ament_add_gtest(test_path_processing test/test_path_processing.cpp)
  target_link_libraries(test_path_processing ${PROJECT_NAME}_core)
  target_compile_definitions(test_path_processing PRIVATE ${_test_data_dir})

  ament_add_gtest(test_observation test/test_observation.cpp)
  target_link_libraries(test_observation ${PROJECT_NAME}_core)
  target_compile_definitions(test_observation PRIVATE ${_test_data_dir})

  ament_add_gtest(test_plan_tracker test/test_plan_tracker.cpp)
  target_link_libraries(test_plan_tracker ${PROJECT_NAME}_core)

  ament_add_gtest(test_configure test/test_configure.cpp)
  target_link_libraries(test_configure ${PROJECT_NAME})

  ament_add_gtest(test_costmap_lookup test/test_costmap_lookup.cpp)
  target_link_libraries(test_costmap_lookup ${PROJECT_NAME})
endif()

ament_export_include_directories(include/${PROJECT_NAME})
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(
  ament_index_cpp
  geometry_msgs
  nav2_core
  nav2_costmap_2d
  nav2_util
  nav_msgs
  pluginlib
  rclcpp
  rclcpp_lifecycle
  tf2
  tf2_geometry_msgs
  tf2_ros)

ament_package()
