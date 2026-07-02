#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Estimates per-point surface normals for an (unstructured) KITTI
 * Velodyne scan by rebuilding its structured range-image layout
 * (row = elevation/ring bucket, col = azimuth bucket) and taking the
 * cross product of the two local tangent directions -- the standard
 * technique for spinning-LiDAR normal estimation used by LOAM-family
 * pipelines. O(1) per point, no neighbor search needed. Points whose 4
 * range-image neighbors aren't all present get a zero normal, which is
 * harmless: the point-to-plane residual is linear in the normal, so a
 * zero normal contributes nothing to the ICP solve (equivalent to
 * excluding the point, with no extra branching needed downstream).
 *
 * d_points: device, n points. d_out_normals: device, n (caller-allocated,
 * indexed identically to d_points -- ready to hand straight to
 * build_grid's d_normals parameter). Returns 0 on success. */
int estimate_normals_range_image(const Point3f *d_points, int n, Point3f *d_out_normals);

#ifdef __cplusplus
}
#endif
