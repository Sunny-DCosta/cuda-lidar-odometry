#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Reads a KITTI Velodyne .bin file: a flat sequence of (x,y,z,reflectance)
 * float32 quadruples, no header. Allocates *out_points with malloc (caller
 * must free); returns 0 on success, nonzero on failure. */
int kitti_load_velodyne_bin(const char *path, Point3f **out_points, int *out_count);

/* Parses the "Tr:" line of a sequence's calib.txt -- the 3x4
 * Velodyne-to-camera0 extrinsic -- into a 4x4 Pose (bottom row 0 0 0 1). */
int kitti_load_calib_tr(const char *calib_path, Pose *out_tr);

/* Writes poses in KITTI trajectory format: one line per frame, 12
 * space-separated numbers (row-major 3x4: the top 3 rows of the 4x4). */
int kitti_write_poses(const char *path, const Pose *poses, int count);

#ifdef __cplusplus
}
#endif
