FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libpcl-dev \
    libopencv-dev \
    libeigen3-dev \
    libboost-all-dev \
    ros-noetic-cv-bridge \
    ros-noetic-tf \
    ros-noetic-pcl-conversions \
    ros-noetic-pcl-ros \
    ros-noetic-image-transport \
    ros-noetic-eigen-conversions \
    ros-noetic-robot-localization \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

# Install GTSAM 4.0.2 (skip wrap module to avoid CMake Boost bug)
RUN git clone https://github.com/borglab/gtsam.git /tmp/gtsam \
    && cd /tmp/gtsam \
    && git checkout 4.0.2 \
    && mkdir build && cd build \
    && cmake .. -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_USE_SYSTEM_EIGEN=ON \
       -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
       -DGTSAM_BUILD_WRAP=OFF -DGTSAM_INSTALL_MATLAB_TOOLBOX=OFF \
       -DGTSAM_INSTALL_CYTHON_TOOLBOX=OFF \
       -DBoost_NO_BOOST_CMAKE=ON \
    && make -j$(nproc) \
    && make install \
    && ldconfig \
    && rm -rf /tmp/gtsam

# Create catkin workspace
RUN mkdir -p /root/catkin_ws/src
WORKDIR /root/catkin_ws/src

# Clone LIO_SAM_6AXIS and remove rviz_satellite (needs OGRE, not needed headless)
RUN git clone https://github.com/JokerJohn/LIO_SAM_6AXIS.git \
    && touch LIO_SAM_6AXIS/rviz_satellite/CATKIN_IGNORE

# Build
WORKDIR /root/catkin_ws
RUN /bin/bash -c 'source /opt/ros/noetic/setup.bash && catkin_make -j$(nproc) -DCMAKE_BUILD_TYPE=Release'

# Ensure GTSAM shared libs are found
RUN ldconfig

# Copy config and launch
COPY params_resepi.yaml /root/catkin_ws/src/LIO_SAM_6AXIS/LIO-SAM-6AXIS/config/
COPY resepi.launch /root/catkin_ws/src/LIO_SAM_6AXIS/LIO-SAM-6AXIS/launch/

# Create output directory
RUN mkdir -p /root/liosam_output

# Entrypoint
COPY entrypoint.sh /root/entrypoint.sh
RUN chmod +x /root/entrypoint.sh

ENTRYPOINT ["/root/entrypoint.sh"]
