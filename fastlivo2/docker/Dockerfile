FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git \
    libpcl-dev libopencv-dev libeigen3-dev libboost-all-dev \
    libfmt-dev libapr1-dev libaprutil1-dev \
    ros-noetic-cv-bridge ros-noetic-tf \
    ros-noetic-pcl-conversions ros-noetic-pcl-ros \
    ros-noetic-image-transport ros-noetic-compressed-image-transport \
    ros-noetic-eigen-conversions \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

# Build Sophus (non-templated/double-only version required by FAST-LIVO2)
# Patch: GCC 9+ libstdc++ makes complex::real()/imag() return by value, not reference
COPY patch_sophus.py /tmp/patch_sophus.py
RUN git clone https://github.com/strasdat/Sophus.git /tmp/Sophus \
    && cd /tmp/Sophus \
    && git checkout a621ff \
    && python3 /tmp/patch_sophus.py /tmp/Sophus \
    && mkdir build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release \
    && make -j$(nproc) && make install \
    && rm -rf /tmp/Sophus \
    && mkdir -p /usr/local/lib/cmake/Sophus \
    && printf 'set(Sophus_INCLUDE_DIRS "/usr/local/include")\nset(Sophus_LIBRARIES "/usr/local/lib/libSophus.so")\nset(Sophus_FOUND TRUE)\n' \
       > /usr/local/lib/cmake/Sophus/SophusConfig.cmake \
    && ldconfig

# Build Livox-SDK (required by livox_ros_driver for message definitions)
RUN git clone https://github.com/Livox-SDK/Livox-SDK.git /tmp/Livox-SDK \
    && cd /tmp/Livox-SDK \
    && mkdir -p build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release \
    && make -j$(nproc) && make install \
    && ldconfig \
    && rm -rf /tmp/Livox-SDK

# Create catkin workspace
RUN mkdir -p /root/catkin_ws/src
WORKDIR /root/catkin_ws/src

# Clone livox_ros_driver (FAST-LIVO2 needs livox_ros_driver/CustomMsg.h)
RUN git clone https://github.com/Livox-SDK/livox_ros_driver.git

# Clone vikit (FAST-LIVO2 dependency)
RUN git clone https://github.com/xuankuzcr/rpg_vikit.git

# Clone FAST-LIVO2
RUN git clone https://github.com/hku-mars/FAST-LIVO2.git

# Build workspace
WORKDIR /root/catkin_ws
RUN /bin/bash -c 'source /opt/ros/noetic/setup.bash && catkin_make -j$(nproc) -DCMAKE_BUILD_TYPE=Release'

# Copy config and launch files
COPY fastlivo2_resepi.yaml /root/catkin_ws/src/FAST-LIVO2/config/
COPY camera_resepi.yaml /root/catkin_ws/src/FAST-LIVO2/config/
COPY resepi.launch /root/catkin_ws/src/FAST-LIVO2/launch/

# Create output directory
RUN mkdir -p /root/fastlivo2_output

# Entrypoint
COPY entrypoint.sh /root/entrypoint.sh
RUN chmod +x /root/entrypoint.sh

ENTRYPOINT ["/root/entrypoint.sh"]
