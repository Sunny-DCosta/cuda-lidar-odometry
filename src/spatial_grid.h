#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A uniform grid over the target cloud, cell size = correspondence
 * rejection threshold, so a 3x3x3 cell search around a query point is
 * exact-NN-then-reject (anything farther is beyond the threshold and
 * would be rejected anyway). Built once per frame pair, reused across
 * every ICP iteration for that pair. All arrays are device-resident. */
typedef struct {
    Point3f *tgt_sorted;  /* device, n_target, reordered by cell */
    Point3f *nrm_sorted;  /* device, n_target, reordered by cell (NULL if unused) */
    int *cell_start;      /* device, n_cells, exclusive-prefix-sum offsets */
    int *cell_count;      /* device, n_cells */
    float grid_min[3];
    float inv_cell;
    int dim[3];
    int n_cells;
    int n_target;
} Grid;

/* Builds a grid over d_target (device pointer, n_target points). d_normals
 * may be NULL (point-to-point stage doesn't need them). bbox_min/max are
 * the target cloud's bounding box, computed by the caller on the host
 * before upload (cheap, done once per frame pair). Returns 0 on success. */
int build_grid(const Point3f *d_target, int n_target, const Point3f *d_normals,
                const float bbox_min[3], const float bbox_max[3],
                float cell_size, Grid *out);

void free_grid(Grid *g);

/* Reorders d_pts (device, n points) by their cell id in grid g, writing
 * to d_out (device, caller-allocated). Used on the SOURCE cloud so that
 * adjacent threads (a warp) process spatially-adjacent query points:
 * their 27-cell searches then walk the same target cells (cache reuse)
 * with similar per-cell point counts (less warp divergence). Sums in the
 * ICP reduction are order-independent, so this changes nothing about the
 * result. Returns 0 on success. */
int reorder_points_by_cell(const Point3f *d_pts, int n, const Grid *g, Point3f *d_out);

#ifdef __cplusplus
}
#endif
