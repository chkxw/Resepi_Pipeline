#!/bin/bash
set -e

# Source ROS environment
source /opt/ros/noetic/setup.bash
source /root/catkin_ws/devel/setup.bash

# Start roscore in background
roscore &
ROSCORE_PID=$!

# Wait for roscore to be ready
echo "Waiting for roscore..."
until rostopic list >/dev/null 2>&1; do
    sleep 0.5
done
echo "roscore ready"

# Start virtual framebuffer (in case any OpenCV GUI calls)
Xvfb :99 -screen 0 1024x768x24 &
export DISPLAY=:99

# Check if bag file exists
if [ ! -f /data/input.bag ]; then
    echo "ERROR: /data/input.bag not found. Mount your bag file with -v /path/to/bag:/data/input.bag"
    exit 1
fi

echo ""
echo "=== Starting R3LIVE++ ==="
echo "Bag: /data/input.bag"
echo "Output: /root/r3live_output/"

# Use simulated time from bag
rosparam set /use_sim_time true

# Start R3LIVE++ in background, capture output
roslaunch r3live r3live_resepi.launch 2>&1 &
R3LIVE_PID=$!

# Wait for R3LIVE++ nodes to register
echo "Waiting for R3LIVE++ nodes..."
sleep 5

# Verify nodes are running
echo "Active nodes:"
rosnode list 2>/dev/null || true
echo ""
echo "Active topics:"
rostopic list 2>/dev/null || true
echo ""

# Play the bag with simulated clock
echo "=== Playing bag file ==="
rosbag play /data/input.bag --clock 2>&1
echo "=== Bag playback complete ==="

# Wait for R3LIVE++ to finish processing remaining data
echo "Waiting for processing to finish..."
sleep 15

# Send SIGINT to R3LIVE++ mapping node to trigger PCD save
echo "=== Triggering PCD save via SIGINT ==="
# Find the r3live_mapping process (the one with our SIGINT handler)
R3LIVE_MAPPING_PID=$(pgrep -f r3live_mapping 2>/dev/null || true)
if [ -n "$R3LIVE_MAPPING_PID" ]; then
    echo "Sending SIGINT to r3live_mapping (PID: $R3LIVE_MAPPING_PID)"
    kill -SIGINT $R3LIVE_MAPPING_PID
    # Wait for save to complete (can take a while for large maps)
    echo "Waiting for PCD save to complete..."
    for i in $(seq 1 120); do
        if ! kill -0 $R3LIVE_MAPPING_PID 2>/dev/null; then
            echo "r3live_mapping exited after ${i}s"
            break
        fi
        sleep 1
    done
else
    echo "WARNING: r3live_mapping process not found"
fi

# Also search more broadly for output files
echo ""
echo "=== Collecting output ==="
find /root -maxdepth 5 -name "*.pcd" -exec cp -v {} /root/r3live_output/ \; 2>/dev/null || true
find /root -maxdepth 5 -name "trajectory*" -exec cp -v {} /root/r3live_output/ \; 2>/dev/null || true
find /root -maxdepth 5 -name "*.ply" -exec cp -v {} /root/r3live_output/ \; 2>/dev/null || true
# Also check .ros directory
find /root/.ros -maxdepth 3 -name "*.pcd" -exec cp -v {} /root/r3live_output/ \; 2>/dev/null || true

echo ""
echo "=== Output files ==="
ls -la /root/r3live_output/

# Cleanup
kill $R3LIVE_PID 2>/dev/null || true
kill $ROSCORE_PID 2>/dev/null || true
echo "=== Done ==="
