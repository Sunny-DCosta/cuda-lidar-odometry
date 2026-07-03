#include "spatial_grid.h"
#include "scratch.h"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdio.h>
#include <math.h>

__global__ void compute_cell_ids_kernel(const Point3f *pts, int n,
                                         float3 grid_min, float inv_cell,
                                         int dimx, int dimy, int dimz,
                                         int *out_cell_id, int *out_point_idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cx = (int)floorf((pts[i].x - grid_min.x) * inv_cell);
    int cy = (int)floorf((pts[i].y - grid_min.y) * inv_cell);
    int cz = (int)floorf((pts[i].z - grid_min.z) * inv_cell);
    cx = cx < 0 ? 0 : (cx >= dimx ? dimx - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= dimy ? dimy - 1 : cy);
    cz = cz < 0 ? 0 : (cz >= dimz ? dimz - 1 : cz);
    out_cell_id[i] = (cx * dimy + cy) * dimz + cz;
    out_point_idx[i] = i;
}

__global__ void gather_points_kernel(const Point3f *pts_in, const Point3f *nrm_in,
                                      const int *sorted_idx, int n,
                                      Point3f *pts_out, Point3f *nrm_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int src = sorted_idx[i];
    pts_out[i] = pts_in[src];
    if (nrm_in != NULL) nrm_out[i] = nrm_in[src];
}

/* All device buffers here are process-lifetime scratch (see scratch.h):
 * build_grid/reorder_points_by_cell run once per frame pair, and the
 * per-pair cudaMalloc/cudaFree churn they used to do was a measurable
 * slice of per-pair wall time. free_grid is consequently a no-op kept
 * only for API compatibility. */
static Scratch s_cell_id, s_point_idx, s_cell_id_sorted, s_point_idx_sorted;
static Scratch s_temp, s_cell_count, s_cell_start, s_tgt_sorted, s_nrm_sorted;
static Scratch s_ro_cell_id, s_ro_point_idx, s_ro_cell_id_sorted, s_ro_point_idx_sorted, s_ro_temp;

int build_grid(const Point3f *d_target, int n_target, const Point3f *d_normals,
               const float bbox_min[3], const float bbox_max[3],
               float cell_size, Grid *out) {
    if (n_target <= 0 || cell_size <= 0.0f) return 1;

    float inv_cell = 1.0f / cell_size;
    float gmin[3] = {bbox_min[0] - cell_size, bbox_min[1] - cell_size, bbox_min[2] - cell_size};
    float gmax[3] = {bbox_max[0] + cell_size, bbox_max[1] + cell_size, bbox_max[2] + cell_size};
    int dim[3];
    for (int k = 0; k < 3; k++) {
        int d = (int)ceilf((gmax[k] - gmin[k]) * inv_cell) + 1;
        dim[k] = d < 1 ? 1 : d;
    }
    long long n_cells_ll = (long long)dim[0] * dim[1] * dim[2];
    if (n_cells_ll > 200000000LL) return 2; /* sanity guard against a runaway cell size */
    int n_cells = (int)n_cells_ll;

    int *d_cell_id = (int *)scratch_get(&s_cell_id, (size_t)n_target * sizeof(int));
    int *d_point_idx = (int *)scratch_get(&s_point_idx, (size_t)n_target * sizeof(int));
    int *d_cell_id_sorted = (int *)scratch_get(&s_cell_id_sorted, (size_t)n_target * sizeof(int));
    int *d_point_idx_sorted = (int *)scratch_get(&s_point_idx_sorted, (size_t)n_target * sizeof(int));

    float3 gmin3 = make_float3(gmin[0], gmin[1], gmin[2]);
    int threads = 256;
    int blocks = (n_target + threads - 1) / threads;
    compute_cell_ids_kernel<<<blocks, threads>>>(d_target, n_target, gmin3, inv_cell,
                                                   dim[0], dim[1], dim[2],
                                                   d_cell_id, d_point_idx);

    /* Sort point indices by cell id (cub::DeviceRadixSort, on-GPU). */
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(NULL, temp_bytes,
                                     d_cell_id, d_cell_id_sorted,
                                     d_point_idx, d_point_idx_sorted,
                                     n_target);
    void *d_temp = scratch_get(&s_temp, temp_bytes);
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes,
                                     d_cell_id, d_cell_id_sorted,
                                     d_point_idx, d_point_idx_sorted,
                                     n_target);

    /* Histogram of cell ids -> per-cell point counts. */
    int *d_cell_count = (int *)scratch_get(&s_cell_count, (size_t)n_cells * sizeof(int));
    temp_bytes = 0;
    cub::DeviceHistogram::HistogramEven(NULL, temp_bytes,
                                         d_cell_id, d_cell_count,
                                         n_cells + 1, 0, n_cells,
                                         n_target);
    d_temp = scratch_get(&s_temp, temp_bytes);
    cub::DeviceHistogram::HistogramEven(d_temp, temp_bytes,
                                         d_cell_id, d_cell_count,
                                         n_cells + 1, 0, n_cells,
                                         n_target);

    /* Exclusive prefix sum of counts -> per-cell start offsets. Sized
     * n_cells+1 with the total point count appended, so a kernel can read
     * a cell's end as cell_start[cell+1] -- adjacent load, usually the
     * same cache line -- instead of a separate cell_count array. */
    int *d_cell_start = (int *)scratch_get(&s_cell_start, ((size_t)n_cells + 1) * sizeof(int));
    temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(NULL, temp_bytes, d_cell_count, d_cell_start, n_cells);
    d_temp = scratch_get(&s_temp, temp_bytes);
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_cell_count, d_cell_start, n_cells);
    cudaMemcpy(d_cell_start + n_cells, &n_target, sizeof(int), cudaMemcpyHostToDevice);

    /* Reorder target points (and normals, if supplied) into cell order so
     * the NN kernel's per-cell scans are over contiguous memory. */
    Point3f *d_tgt_sorted = (Point3f *)scratch_get(&s_tgt_sorted, (size_t)n_target * sizeof(Point3f));
    Point3f *d_nrm_sorted = NULL;
    if (d_normals != NULL)
        d_nrm_sorted = (Point3f *)scratch_get(&s_nrm_sorted, (size_t)n_target * sizeof(Point3f));
    gather_points_kernel<<<blocks, threads>>>(d_target, d_normals, d_point_idx_sorted, n_target,
                                               d_tgt_sorted, d_nrm_sorted);

    out->tgt_sorted = d_tgt_sorted;
    out->nrm_sorted = d_nrm_sorted;
    out->cell_start = d_cell_start;
    out->cell_count = d_cell_count;
    out->grid_min[0] = gmin[0]; out->grid_min[1] = gmin[1]; out->grid_min[2] = gmin[2];
    out->inv_cell = inv_cell;
    out->dim[0] = dim[0]; out->dim[1] = dim[1]; out->dim[2] = dim[2];
    out->n_cells = n_cells;
    out->n_target = n_target;

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "build_grid CUDA error: %s\n", cudaGetErrorString(err));
        return 3;
    }
    return 0;
}

int reorder_points_by_cell(const Point3f *d_pts, int n, const Grid *g, Point3f *d_out) {
    if (n <= 0) return 1;

    int *d_cell_id = (int *)scratch_get(&s_ro_cell_id, (size_t)n * sizeof(int));
    int *d_point_idx = (int *)scratch_get(&s_ro_point_idx, (size_t)n * sizeof(int));
    int *d_cell_id_sorted = (int *)scratch_get(&s_ro_cell_id_sorted, (size_t)n * sizeof(int));
    int *d_point_idx_sorted = (int *)scratch_get(&s_ro_point_idx_sorted, (size_t)n * sizeof(int));

    float3 gmin3 = make_float3(g->grid_min[0], g->grid_min[1], g->grid_min[2]);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    compute_cell_ids_kernel<<<blocks, threads>>>(d_pts, n, gmin3, g->inv_cell,
                                                   g->dim[0], g->dim[1], g->dim[2],
                                                   d_cell_id, d_point_idx);

    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(NULL, temp_bytes,
                                     d_cell_id, d_cell_id_sorted,
                                     d_point_idx, d_point_idx_sorted, n);
    void *d_temp = scratch_get(&s_ro_temp, temp_bytes);
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes,
                                     d_cell_id, d_cell_id_sorted,
                                     d_point_idx, d_point_idx_sorted, n);

    gather_points_kernel<<<blocks, threads>>>(d_pts, NULL, d_point_idx_sorted, n,
                                               d_out, NULL);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

void free_grid(Grid *g) {
    /* No-op: all grid storage is process-lifetime scratch (see above).
     * Kept so callers don't need to change. */
    g->tgt_sorted = NULL; g->nrm_sorted = NULL; g->cell_start = NULL; g->cell_count = NULL;
}
