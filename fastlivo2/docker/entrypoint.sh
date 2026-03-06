#!/bin/bash
set -e

source /opt/ros/noetic/setup.bash
source /root/catkin_ws/devel/setup.bash

echo "[FASTLIVO2] Starting roscore..."
roscore &
ROSCORE_PID=$!

# Wait for roscore
until rostopic list >/dev/null 2>&1; do sleep 0.5; done
echo "[FASTLIVO2] roscore ready"

# Virtual framebuffer for any OpenCV GUI calls
Xvfb :99 -screen 0 1024x768x24 &
export DISPLAY=:99

# Check bag file
if [ ! -f /data/input.bag ]; then
    echo "ERROR: /data/input.bag not found."
    echo "Mount your bag: -v /path/to/bag:/data/input.bag:ro"
    exit 1
fi

# Playback rate — FAST-LIVO2 averages ~0.09s per frame at 10Hz input.
# Playing at 1.0x causes a massive backlog. 0.5x keeps the node near real-time.
BAG_RATE="${BAG_RATE:-0.5}"

echo ""
echo "=== Starting FAST-LIVO2 ==="
echo "Bag: /data/input.bag"
echo "Bag rate: ${BAG_RATE}x"
echo "Output: /root/fastlivo2_output/"

# Use simulated time from bag
rosparam set /use_sim_time true

# Create Log directories that FAST-LIVO2 expects (relative to ROOT_DIR)
FAST_LIVO2_DIR="/root/catkin_ws/src/FAST-LIVO2"
mkdir -p "$FAST_LIVO2_DIR/Log/pcd"
mkdir -p "$FAST_LIVO2_DIR/Log/result"
mkdir -p "$FAST_LIVO2_DIR/Log/image"

# Launch FAST-LIVO2 — redirect to log file (no pipe, so we get real PIDs)
roslaunch fast_livo resepi.launch > /root/fastlivo2_output/fastlivo2.log 2>&1 &
LAUNCH_PID=$!

echo "[FASTLIVO2] Waiting for nodes (launch PID=$LAUNCH_PID)..."
sleep 5

echo "Active nodes:"
rosnode list 2>/dev/null || true
echo ""
echo "Active topics:"
rostopic list 2>/dev/null || true
echo ""

# Play bag at reduced rate to prevent frame backlog
echo "=== Playing bag file (rate=${BAG_RATE}x) ==="
rosbag play /data/input.bag --clock -r "$BAG_RATE" 2>&1 | tail -20
echo "=== Bag playback complete ==="

# Wait for FAST-LIVO2 to drain its internal buffer.
# With 0.5x playback, the node keeps up in real-time, so minimal backlog.
DRAIN_WAIT="${DRAIN_WAIT:-30}"
echo "[FASTLIVO2] Waiting ${DRAIN_WAIT}s for node to finish processing..."
sleep "$DRAIN_WAIT"

# Use rosnode kill for clean shutdown (triggers destructors -> savePCD)
echo "[FASTLIVO2] Killing ROS nodes for clean shutdown..."
rosnode kill /laserMapping 2>/dev/null || true
sleep 5

# Also SIGINT roslaunch itself
kill -INT $LAUNCH_PID 2>/dev/null || true
sleep 3

# If still alive, force kill
kill -9 $LAUNCH_PID 2>/dev/null || true
sleep 1

# Collect output files
echo "=== Collecting output ==="
OUTPUT_DIR="/root/fastlivo2_output"

# Copy trajectory file (TUM format from Log/result/)
if [ -d "$FAST_LIVO2_DIR/Log/result" ]; then
    cp -v "$FAST_LIVO2_DIR"/Log/result/*.txt "$OUTPUT_DIR/" 2>/dev/null || true
fi

# Copy only the LAST PCD file (final accumulated map)
if [ -d "$FAST_LIVO2_DIR/Log/pcd" ]; then
    LAST_PCD=$(ls -t "$FAST_LIVO2_DIR"/Log/pcd/*.pcd 2>/dev/null | head -1)
    if [ -n "$LAST_PCD" ]; then
        PCD_COUNT=$(ls "$FAST_LIVO2_DIR"/Log/pcd/*.pcd 2>/dev/null | wc -l)
        cp -v "$LAST_PCD" "$OUTPUT_DIR/final_map.pcd"
        echo "[FASTLIVO2] Kept last PCD as final_map.pcd ($PCD_COUNT intermediate PCDs discarded)"
    fi
    cp -v "$FAST_LIVO2_DIR"/Log/pcd/*.txt "$OUTPUT_DIR/" 2>/dev/null || true
fi

# Copy mat_out/mat_pre/imu log files
cp -v "$FAST_LIVO2_DIR"/Log/mat_out.txt "$OUTPUT_DIR/" 2>/dev/null || true
cp -v "$FAST_LIVO2_DIR"/Log/mat_pre.txt "$OUTPUT_DIR/" 2>/dev/null || true
cp -v "$FAST_LIVO2_DIR"/Log/imu.txt "$OUTPUT_DIR/" 2>/dev/null || true

# Also collect the log we redirected
echo ""
echo "=== Last 20 lines of FAST-LIVO2 log ==="
tail -20 "$OUTPUT_DIR/fastlivo2.log" 2>/dev/null || true

# Copy output to mounted volume
echo ""
echo "=== Copying to /output/ ==="
if [ -d /output ]; then
    cp -rv "$OUTPUT_DIR"/* /output/ 2>/dev/null || true
fi

echo ""
echo "=== Output files ==="
ls -lh "$OUTPUT_DIR/" 2>/dev/null || echo "No output files found"
ls -lh /output/ 2>/dev/null || true

# Print frame count for tuning interval parameter
POSE_FILE="$OUTPUT_DIR/resepi.txt"
if [ -f "$POSE_FILE" ]; then
    FRAME_COUNT=$(wc -l < "$POSE_FILE")
    echo ""
    echo "=== Summary ==="
    echo "Total LiDAR frames processed: $FRAME_COUNT"
    echo "To get a single PCD, set pcd_save interval >= $FRAME_COUNT"
fi

# Cleanup
kill $ROSCORE_PID 2>/dev/null || true
echo "=== Done ==="
