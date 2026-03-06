#!/bin/bash
set -e

# R3LIVE++ pipeline for RESEPI data
# Usage: ./run_r3live.sh [parsed_dir] [output_dir]
#
# Defaults:
#   parsed_dir = /tmp/resepi_parsed
#   output_dir = /tmp/r3live_output

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARSED_DIR="${1:-/tmp/resepi_parsed}"
OUTPUT_DIR="${2:-/tmp/r3live_output}"
BAG_FILE="/tmp/resepi.bag"
DOCKER_IMAGE="r3live"

echo "=== R3LIVE++ Pipeline for RESEPI ==="
echo "Parsed data: $PARSED_DIR"
echo "Output dir:  $OUTPUT_DIR"
echo ""

# -------------------------------------------------------
# Step 1: Convert parsed data → ROS 1 bag
# -------------------------------------------------------
echo "--- Step 1: Convert to ROS 1 bag ---"
if [ -f "$BAG_FILE" ]; then
    echo "Bag already exists: $BAG_FILE ($(du -h "$BAG_FILE" | cut -f1))"
    echo "  Delete it to reconvert, or press Enter to skip"
    read -r
else
    python3 "$SCRIPT_DIR/resepi_to_rosbag.py" "$PARSED_DIR" -o "$BAG_FILE"
fi
echo ""

# -------------------------------------------------------
# Step 2: Build Docker image (if not already built)
# -------------------------------------------------------
echo "--- Step 2: Build Docker image ---"
if docker image inspect "$DOCKER_IMAGE" >/dev/null 2>&1; then
    echo "Docker image '$DOCKER_IMAGE' already exists, skipping build"
    echo "  Run 'docker rmi $DOCKER_IMAGE' to force rebuild"
else
    echo "Building Docker image (this will take a while on first run)..."
    docker build -t "$DOCKER_IMAGE" "$SCRIPT_DIR/docker/"
fi
echo ""

# -------------------------------------------------------
# Step 3: Run R3LIVE++ in Docker
# -------------------------------------------------------
echo "--- Step 3: Run R3LIVE++ ---"
mkdir -p "$OUTPUT_DIR"

docker run --rm \
    -v "$BAG_FILE":/data/input.bag:ro \
    -v "$OUTPUT_DIR":/root/r3live_output \
    "$DOCKER_IMAGE"

echo ""
echo "=== Pipeline complete ==="
echo "Output: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
