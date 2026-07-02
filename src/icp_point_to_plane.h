#pragma once

#include "types.h"
#include "icp_point_to_point.h" /* reuses the ICPResult struct */

#ifdef __cplusplus
extern "C" {
#endif

/* Point-to-plane ICP between two KITTI frames: target normals are
 * estimated on-device via the range-image technique (normals.h), then
 * each iteration solves a 6x6 normal-equation system (accumulated on
 * the GPU with atomics, solved on the host with a small Cholesky --
 * porting the math from the earlier Warp/Python grid-mode kernel to
 * CUDA C). More accurate than point-to-point on flat-road-dominated
 * automotive LiDAR, where point-to-point degenerates (ground points
 * "slide" along the road with near-zero cost). Self-contained like
 * run_icp_point_to_point: uploads, builds, iterates, downloads. */
int run_icp_point_to_plane(const Point3f *h_source, int n_source,
                            const Point3f *h_target, int n_target,
                            float max_corr_dist, int max_iterations,
                            const Pose *init, ICPResult *out);

#ifdef __cplusplus
}
#endif
