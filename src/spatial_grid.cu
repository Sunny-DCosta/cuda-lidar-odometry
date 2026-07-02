#include "spatial_grid.h"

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

    int *d_cell_id = NULL, *d_point_idx = NULL;
    int *d_cell_id_sorted = NULL, *d_point_idx_sorted = NULL;
    cudaMalloc(&d_cell_id, (size_t)n_target * sizeof(int));
    cudaMalloc(&d_point_idx, (size_t)n_target * sizeof(int));
    cudaMalloc(&d_cell_id_sorted, (size_t)n_target * sizeof(int));
    cudaMalloc(&d_point_idx_sorted, (size_t)n_target * sizeof(int));

    float3 gmin3 = make_float3(gmin[0], gmin[1], gmin[2]);
    int threads = 256;
    int blocks = (n_target + threads - 1) / threads;
    compute_cell_ids_kernel<<<blocks, threads>>>(d_target, n_target, gmin3, inv_cell,
                                                   dim[0], dim[1], dim[2],
                                                   d_cell_id, d_point_idx);

    /* Sort point indices by cell id -- this is the step that moved from
     * NumPy/CPU (the Warp version) to cub::DeviceRadixSort on GPU. */
    void *d_temp = NULL;
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes,
                                     d_cell_id, d_cell_id_sorted,
                                     d_point_idx, d_point_idx_sorted,
                                     n_target);
    cudaMalloc(&d_temp, temp_bytes);
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes,
                                     d_cell_id, d_cell_id_sorted,
                                     d_point_idx, d_point_idx_sorted,
                                     n_target);
    cudaFree(d_temp);
    d_temp = NULL; temp_bytes = 0;

    /* Histogram of cell ids -> per-cell point counts. */
    int *d_cell_count = NULL;
    cudaMalloc(&d_cell_count, (size_t)n_cells * sizeof(int));
    cub::DeviceHistogram::HistogramEven(d_temp, temp_bytes,
                                         d_cell_id, d_cell_count,
                                         n_cells + 1, 0, n_cells,
                                         n_target);
    cudaMalloc(&d_temp, temp_bytes);
    cub::DeviceHistogram::HistogramEven(d_temp, temp_bytes,
                                         d_cell_id, d_cell_count,
                                         n_cells + 1, 0, n_cells,
                                         n_target);
    cudaFree(d_temp);
    d_temp = NULL; temp_bytes = 0;

    /* Exclusive prefix sum of counts -> per-cell start offsets. */
    int *d_cell_start = NULL;
    cudaMalloc(&d_cell_start, (size_t)n_cells * sizeof(int));
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_cell_count, d_cell_start, n_cells);
    cudaMalloc(&d_temp, temp_bytes);
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_cell_count, d_cell_start, n_cells);
    cudaFree(d_temp);

    /* Reorder target points (and normals, if supplied) into cell order so
     * the NN kernel's per-cell scans are over contiguous memory. */
    Point3f *d_tgt_sorted = NULL, *d_nrm_sorted = NULL;
    cudaMalloc(&d_tgt_sorted, (size_t)n_target * sizeof(Point3f));
    if (d_normals != NULL) cudaMalloc(&d_nrm_sorted, (size_t)n_target * sizeof(Point3f));
    gather_points_kernel<<<blocks, threads>>>(d_target, d_normals, d_point_idx_sorted, n_target,
                                               d_tgt_sorted, d_nrm_sorted);

    cudaFree(d_cell_id);
    cudaFree(d_point_idx);
    cudaFree(d_cell_id_sorted);
    cudaFree(d_point_idx_sorted);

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

void free_grid(Grid *g) {
    if (g->tgt_sorted) cudaFree(g->tgt_sorted);
    if (g->nrm_sorted) cudaFree(g->nrm_sorted);
    if (g->cell_start) cudaFree(g->cell_start);
    if (g->cell_count) cudaFree(g->cell_count);
    g->tgt_sorted = NULL; g->nrm_sorted = NULL; g->cell_start = NULL; g->cell_count = NULL;
}
