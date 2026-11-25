# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

ARG ROS_DISTRO=lyrical
FROM ros:${ROS_DISTRO}-ros-base

ARG ROS_DISTRO
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        curl \
        git \
        libegl1 \
        libgl1 \
        libgl1-mesa-dri \
        libglfw3 \
        libglu1-mesa \
        libglvnd0 \
        libglx-mesa0 \
        libxcursor1 \
        libxinerama1 \
        libxrandr2 \
        mesa-utils \
        python3-colcon-common-extensions \
        python3-pip \
        python3-rosdep \
        python3-vcstool \
        sudo \
        xterm \
    && rm -rf /var/lib/apt/lists/*

RUN rosdep update --rosdistro ${ROS_DISTRO}

COPY andino_rl_controller.repos /tmp/andino_rl_controller.repos
RUN mkdir -p /ws/src \
    && vcs import /ws/src < /tmp/andino_rl_controller.repos \
    && for p in andino_base andino_control andino_bringup andino_hardware andino_firmware; do touch /ws/src/andino/$p/COLCON_IGNORE; done \
    && apt-get update \
    && rosdep install -i -y --rosdistro ${ROS_DISTRO} --skip-keys mujoco_vendor --from-paths /ws/src \
    && rm -rf /tmp/andino_rl_controller.repos /var/lib/apt/lists/* \
    && chmod -R a+rX /ws \
    && chown 1000:1000 /ws \
    && mkdir /ws/build /ws/install /ws/log \
    && chmod 0777 /ws/build /ws/install /ws/log

COPY --from=ghcr.io/astral-sh/uv:0.9.0 /uv /uvx /bin/

# ROS dependencies of the repo's ROS packages (only package.xml, so code edits keep the cache).
COPY andino_rl_nav2_controller/package.xml /tmp/rosdeps/andino_rl_nav2_controller/package.xml
COPY andino_rl_controller_bringup/package.xml /tmp/rosdeps/andino_rl_controller_bringup/package.xml
COPY andino_mujoco_description/package.xml /tmp/rosdeps/andino_mujoco_description/package.xml
COPY mujoco_vendor/package.xml /tmp/rosdeps/mujoco_vendor/package.xml
RUN apt-get update \
    && rosdep install -i -y --rosdistro ${ROS_DISTRO} --from-paths /tmp/rosdeps /ws/src \
    && rm -rf /tmp/rosdeps /var/lib/apt/lists/*

# CPU-only libtorch for the controller plugin, from the PyTorch wheel matching training/uv.lock.
# Kept in its own venv so its Python deps do not shadow the ROS system packages.
ARG TORCH_VERSION=2.11.0
RUN uv venv --python /usr/bin/python3 /opt/torch \
    && uv pip install --python /opt/torch/bin/python --no-cache \
        --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
    && ln -s "$(/opt/torch/bin/python -c 'import torch, os; print(os.path.dirname(torch.__file__))')" /opt/torch/torch \
    && test ! -e /opt/torch/torch/lib/libtorch_cuda.so
ENV TORCH_CMAKE_PREFIX=/opt/torch/torch/share/cmake

RUN printf '\nsource /opt/ros/%s/setup.bash\nif [ -f /ws/install/setup.bash ]; then\n  source /ws/install/setup.bash\nfi\n' "${ROS_DISTRO}" >> /etc/bash.bashrc

WORKDIR /ws
CMD ["/bin/bash"]
