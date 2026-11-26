# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.10)
project(andino_mujoco_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config meshes mjcf urdf
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
