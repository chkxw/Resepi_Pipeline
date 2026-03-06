#!/bin/bash
set -e

source /opt/ros/noetic/setup.bash
source /root/catkin_ws/devel/setup.bash

echo "[LIOSAM] Starting roscore..."
roscore &
sleep 3

echo "[LIOSAM] Setting use_sim_time=true"
rosparam set /use_sim_time true

echo "[LIOSAM] Launching LIO_SAM_6AXIS..."
roslaunch lio_sam_6axis resepi.launch &
LAUNCH_PID=$!
sleep 5

echo "[LIOSAM] Playing bag: /data/input.bag"
rosbag play /data/input.bag --clock -r 1.0 2>&1 | tail -5
echo "[LIOSAM] Bag playback finished."

# Give LIO-SAM time to finish processing remaining messages
echo "[LIOSAM] Waiting 30s for processing to complete..."
sleep 30

# Call save_map service
echo "[LIOSAM] Calling save_map service..."
rosservice call /lio_sam_6axis/save_map "{}" 2>&1 || echo "[LIOSAM] save_map service call failed"

# Wait for file I/O
sleep 10

# Search everywhere for output files
echo "[LIOSAM] Searching for PCD/trajectory files..."
find / -name "*.pcd" -o -name "optimized_odom_tum.txt" -o -name "globalmap*" 2>/dev/null | head -30

# Copy from the DataSaver output path: saveDirectory + sequence = /root/liosam_output/resepi/
SAVE_DIR="/root/liosam_output/resepi"
if [ -d "$SAVE_DIR" ]; then
    echo "[LIOSAM] Found output at $SAVE_DIR:"
    ls -la "$SAVE_DIR/"
    echo "[LIOSAM] Copying to /output/..."
    cp -r "$SAVE_DIR"/* /output/ 2>/dev/null || true
fi

# Also check parent
if [ -d /root/liosam_output ]; then
    echo "[LIOSAM] /root/liosam_output contents:"
    find /root/liosam_output -type f | head -20
fi

echo "[LIOSAM] Sending SIGINT to trigger graceful shutdown..."
kill -INT $LAUNCH_PID 2>/dev/null || true
sleep 15

# Final copy after shutdown
if [ -d "$SAVE_DIR" ]; then
    echo "[LIOSAM] Final copy from $SAVE_DIR:"
    ls -la "$SAVE_DIR/"
    cp -r "$SAVE_DIR"/* /output/ 2>/dev/null || true
fi

echo "[LIOSAM] Output files:"
ls -la /output/ 2>/dev/null || echo "[LIOSAM] No files in /output/"

echo "[LIOSAM] Done."
