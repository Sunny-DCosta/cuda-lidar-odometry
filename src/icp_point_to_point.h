#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    Pose transform;  /* T_rel: maps source-frame points into target-frame coords */
    double fitness;  /* inlier fraction */
    double rmse;     /* inlier RMSE, meters */
} ICPResult;

/* Point-to-point ICP (Kabsch/SVD correction) between two KITTI frames.
 * Self-contained: uploads both clouds, builds the grid, iterates on the
 * GPU, downloads the result. init is the starting pose guess (identity
 * is fine for KITTI frame-to-frame -- consecutive scans are already
 * close). Returns 0 on success. */
int run_icp_point_to_point(const Point3f *h_source, int n_source,
                            const Point3f *h_target, int n_target,
                            float max_corr_dist, int max_iterations,
                            const Pose *init, ICPResult *out);

#ifdef __cplusplus
}
#endif
