#pragma once

#include "types.h"
#include "icp_point_to_point.h" /* reuses the ICPResult struct */

#ifdef __cplusplus
extern "C" {
#endif

/* Fully on-device point-to-plane ICP: unlike run_icp_point_to_plane, the
 * pose state, the 6x6 Cholesky solve (cuSOLVER dense), and the pose
 * update all live on the GPU, so the 30-iteration loop has zero host
 * round-trips and can be captured once as a CUDA Graph and replayed --
 * removing the per-iteration kernel-launch and cudaMemcpy overhead that
 * the earlier (host-loop) version paid every iteration. */
int run_icp_point_to_plane_graph(const Point3f *h_source, int n_source,
                                  const Point3f *h_target, int n_target,
                                  float max_corr_dist, int max_iterations,
                                  const Pose *init, ICPResult *out);

#ifdef __cplusplus
}
#endif
