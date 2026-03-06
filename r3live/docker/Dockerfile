FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libpcl-dev \
    libopencv-dev \
    libcgal-dev \
    libeigen3-dev \
    ros-noetic-cv-bridge \
    ros-noetic-tf \
    ros-noetic-pcl-conversions \
    ros-noetic-pcl-ros \
    ros-noetic-image-transport \
    ros-noetic-compressed-image-transport \
    ros-noetic-eigen-conversions \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

# Create catkin workspace
RUN mkdir -p /root/catkin_ws/src

# Clone Livox ROS driver (build dependency for R3LIVE++)
WORKDIR /root/catkin_ws/src
RUN git clone https://github.com/Livox-SDK/livox_ros_driver.git

# Clone R3LIVE++
RUN git clone https://github.com/hku-mars/r3live.git

# Patch r3live.cpp to save PCD on SIGINT (instead of only on keyboard 'S')
COPY save_on_exit.cpp /tmp/save_on_exit.cpp
RUN cp /tmp/save_on_exit.cpp /root/catkin_ws/src/r3live/r3live/src/r3live.cpp

# Build
WORKDIR /root/catkin_ws
RUN /bin/bash -c 'source /opt/ros/noetic/setup.bash && catkin_make -j$(nproc)'

# Copy config and launch files into correct locations
# Config goes to repo root's config/ dir (launch uses $(find r3live)/../config/)
COPY r3live_resepi.yaml /root/catkin_ws/src/r3live/config/
# Launch goes to the ROS package's launch/ dir (r3live/r3live/launch/)
COPY r3live_resepi.launch /root/catkin_ws/src/r3live/r3live/launch/

# Create output directory
RUN mkdir -p /root/r3live_output

# Entrypoint
COPY entrypoint.sh /root/entrypoint.sh
RUN chmod +x /root/entrypoint.sh

ENTRYPOINT ["/root/entrypoint.sh"]
