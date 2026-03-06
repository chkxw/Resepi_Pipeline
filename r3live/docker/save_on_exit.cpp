/*
This code is the implementation of our paper "R3LIVE: A Robust, Real-time, RGB-colored,
LiDAR-Inertial-Visual tightly-coupled state Estimation and mapping package".

Author: Jiarong Lin   < ziv.lin.ljr@gmail.com >

If you use any code of this repo in your academic research, please cite at least
one of our papers:
[1] Lin, Jiarong, and Fu Zhang. "R3LIVE: A Robust, Real-time, RGB-colored,
    LiDAR-Inertial-Visual tightly-coupled state Estimation and mapping package."
[2] Xu, Wei, et al. "Fast-lio2: Fast direct lidar-inertial odometry."
[3] Lin, Jiarong, et al. "R2LIVE: A Robust, Real-time, LiDAR-Inertial-Visual
     tightly-coupled state Estimator and mapping."
[4] Xu, Wei, and Fu Zhang. "Fast-lio: A fast, robust lidar-inertial odometry
    package by tightly-coupled iterated kalman filter."
[5] Cai, Yixi, Wei Xu, and Fu Zhang. "ikd-Tree: An Incremental KD Tree for
    Robotic Applications."
[6] Lin, Jiarong, and Fu Zhang. "Loam-livox: A fast, robust, high-precision
    LiDAR odometry and mapping package for LiDARs of small FoV."

For commercial use, please contact me < ziv.lin.ljr@gmail.com > and
Dr. Fu Zhang < fuzhang@hku.hk >.

 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions are met:

 1. Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
 2. Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.
 3. Neither the name of the copyright holder nor the names of its
    contributors may be used to endorse or promote products derived from this
    software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 POSSIBILITY OF SUCH DAMAGE.
*/
#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <opencv2/opencv.hpp>
#include <common_lib.h>
#include <kd_tree/ikd_Tree.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <opencv2/core/eigen.hpp>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <FOV_Checker/FOV_Checker.h>

#include "r3live.hpp"

#include "loam/IMU_Processing.hpp"
#include "tools_logger.hpp"
#include "tools_color_printf.hpp"
#include "tools_eigen.hpp"
#include "tools_data_io.hpp"
#include "tools_timer.hpp"
#include "tools_openCV_3_to_4.hpp"

Camera_Lidar_queue g_camera_lidar_queue;
MeasureGroup Measures;
StatesGroup g_lio_state;
std::string data_dump_dir = std::string("/mnt/0B3B134F0B3B134F/color_temp_r3live/");

R3LIVE * g_r3live_instance = nullptr;

// Memory-efficient PCD save: two-pass approach
// Pass 1: count qualifying points
// Pass 2: write them directly to file
// Avoids allocating a full pcl::PointCloud copy (which OOMs on 28M+ points)
void save_pcd_streaming(Global_map &map, const std::string &dir_name,
                        const std::string &file_name, int min_views)
{
    Common_tools::create_dir(dir_name);
    std::string full_path = dir_name + file_name + ".pcd";

    long pt_size = map.m_rgb_pts_vec.size();
    printf("[R3LIVE] Map has %ld points total, filtering with min_views=%d\n", pt_size, min_views);
    fflush(stdout);

    // Pass 1: count qualifying points
    long pt_count = 0;
    for (long i = 0; i < pt_size; i++)
    {
        if (map.m_rgb_pts_vec[i]->m_N_rgb >= min_views)
            pt_count++;
    }
    printf("[R3LIVE] %ld points pass filter (min_views=%d)\n", pt_count, min_views);
    fflush(stdout);

    if (pt_count == 0 && min_views > 0)
    {
        printf("[R3LIVE] No points pass filter (min_views=%d), skipping.\n", min_views);
        return;
    }

    // Pass 2: write PCD binary directly
    FILE *fp = fopen(full_path.c_str(), "wb");
    if (!fp)
    {
        printf("[R3LIVE] ERROR: Cannot open %s for writing\n", full_path.c_str());
        return;
    }

    // Write PCD header
    fprintf(fp, "# .PCD v0.7 - Point Cloud Data file format\n");
    fprintf(fp, "VERSION 0.7\n");
    fprintf(fp, "FIELDS x y z rgb\n");
    fprintf(fp, "SIZE 4 4 4 4\n");
    fprintf(fp, "TYPE F F F F\n");
    fprintf(fp, "COUNT 1 1 1 1\n");
    fprintf(fp, "WIDTH %ld\n", pt_count);
    fprintf(fp, "HEIGHT 1\n");
    fprintf(fp, "VIEWPOINT 0 0 0 1 0 0 0\n");
    fprintf(fp, "POINTS %ld\n", pt_count);
    fprintf(fp, "DATA binary\n");

    // Write points
    long written = 0;
    for (long i = 0; i < pt_size; i++)
    {
        if (map.m_rgb_pts_vec[i]->m_N_rgb < min_views)
            continue;

        float x = (float)map.m_rgb_pts_vec[i]->m_pos[0];
        float y = (float)map.m_rgb_pts_vec[i]->m_pos[1];
        float z = (float)map.m_rgb_pts_vec[i]->m_pos[2];

        // Pack RGB into float (PCL convention)
        uint8_t r = (uint8_t)map.m_rgb_pts_vec[i]->m_rgb[2];
        uint8_t g = (uint8_t)map.m_rgb_pts_vec[i]->m_rgb[1];
        uint8_t b = (uint8_t)map.m_rgb_pts_vec[i]->m_rgb[0];
        uint32_t rgb_packed = ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
        float rgb_float;
        memcpy(&rgb_float, &rgb_packed, sizeof(float));

        fwrite(&x, sizeof(float), 1, fp);
        fwrite(&y, sizeof(float), 1, fp);
        fwrite(&z, sizeof(float), 1, fp);
        fwrite(&rgb_float, sizeof(float), 1, fp);
        written++;

        if (written % 1000000 == 0)
        {
            printf("[R3LIVE] Written %ld / %ld points (%.1f%%)\n",
                   written, pt_count, 100.0 * written / pt_count);
            fflush(stdout);
        }
    }
    fclose(fp);
    printf("[R3LIVE] Saved %ld points to %s\n", written, full_path.c_str());
    fflush(stdout);
}

void sigint_handler(int sig)
{
    printf("\n[R3LIVE] Caught SIGINT, saving point cloud maps...\n");
    fflush(stdout);
    if (g_r3live_instance != nullptr)
    {
        // Save colored points (filtered by minimum views)
        save_pcd_streaming(
            g_r3live_instance->m_map_rgb_pts,
            g_r3live_instance->m_map_output_dir,
            std::string("/rgb_pt"),
            g_r3live_instance->m_pub_pt_minimum_views);
        // Save full map (all points, no filter)
        save_pcd_streaming(
            g_r3live_instance->m_map_rgb_pts,
            g_r3live_instance->m_map_output_dir,
            std::string("/all_pt"),
            0);
    }
    ros::shutdown();
    exit(0);
}

int main(int argc, char **argv)
{
    printf_program("R3LIVE: A Robust, Real-time, RGB-colored, LiDAR-Inertial-Visual tightly-coupled state Estimation and mapping package");
    Common_tools::printf_software_version();
    Eigen::initParallel();
    ros::init(argc, argv, "R3LIVE_main");
    R3LIVE * fast_lio_instance = new R3LIVE();
    g_r3live_instance = fast_lio_instance;
    signal(SIGINT, sigint_handler);
    ros::Rate rate(5000);
    bool status = ros::ok();
    ros::spin();
}
