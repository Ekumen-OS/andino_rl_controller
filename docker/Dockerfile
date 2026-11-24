ARG ROS_DISTRO=jazzy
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
    && apt-get update \
    && rosdep install -i -y --rosdistro ${ROS_DISTRO} --from-paths /ws/src \
    && rm -rf /tmp/andino_rl_controller.repos /var/lib/apt/lists/* \
    && chmod -R a+rX /ws \
    && chown 1000:1000 /ws

COPY --from=ghcr.io/astral-sh/uv:0.9.0 /uv /uvx /bin/

RUN printf '\nsource /opt/ros/%s/setup.bash\nif [ -f /ws/install/setup.bash ]; then\n  source /ws/install/setup.bash\nfi\n' "${ROS_DISTRO}" >> /etc/bash.bashrc

WORKDIR /ws
CMD ["/bin/bash"]
