#include "icp_point_to_plane.h"
#include "spatial_grid.h"
#include "normals.h"
#include "linalg.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* Accumulator layout: ata[36] (row-major 6x6, A^T A) | atb[6] (A^T b) |
 * [42]=inlier_count | [43]=sum_sq_dist. Same normal-equation structure
 * as the Warp version's nn_grid_point_to_plane kernel (gpu_registration.py),
 * just accumulated with CUDA atomics instead of Warp's wp.atomic_add. */
#define ACC_SIZE 44

/* Nsight Compute (results/ncu_baseline.ncu-rep) measured this kernel at
 * 44.3% compute and 44.3% memory throughput but only 26.7% of cycles with
 * an eligible warp -- a latency-bound profile, not bandwidth- or
 * compute-bound. The top stall reason (53.8% of stall cycles) was
 * "waiting for the L1 instruction queue for global memory operations":
 * every one of up to ~124k threads that finds a correspondence does 42
 * atomicAdd()s.
 *
 * First attempt (results/ncu_opt1_shared_reduction.ncu-rep): relocate
 * those atomics from global to __shared__ memory, one global flush per
 * block. This did NOT help (duration 1.70ms -> 1.73ms) -- the baseline's
 * L2 hit rate was already 96.9%, so the atomics were resolving from
 * cache, not round-tripping to DRAM. Moving *where* an atomic lands
 * doesn't help when the cost is *how many* atomic instructions a warp
 * has to issue serially in the first place.
 *
 * Real fix: a warp-shuffle reduction. __shfl_down_sync combines all 32
 * threads in a warp into one value entirely in registers -- no memory
 * traffic, no atomics -- so only ONE thread per warp (not per thread)
 * ever touches the global accumulator. That's up to a 32x cut in atomic
 * instruction count, directly targeting the diagnosed bottleneck. */
__global__ void icp_point_to_plane_kernel(
    const Point3f *src, int n_src,
    Mat3f R, float3 t,
    const Point3f *tgt_sorted, const Point3f *nrm_sorted,
    const int *cell_start, const int *cell_count,
    float3 grid_min, float inv_cell, int dimx, int dimy, int dimz,
    float max_d2,
    double *acc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = false;
    double a[6] = {0, 0, 0, 0, 0, 0};
    double b = 0.0;
    float best_d = 0.0f;

    if (i < n_src) {
        Point3f s = src[i];
        float3 p;
        p.x = R.m[0] * s.x + R.m[1] * s.y + R.m[2] * s.z + t.x;
        p.y = R.m[3] * s.x + R.m[4] * s.y + R.m[5] * s.z + t.y;
        p.z = R.m[6] * s.x + R.m[7] * s.y + R.m[8] * s.z + t.z;

        int cx = (int)floorf((p.x - grid_min.x) * inv_cell);
        int cy = (int)floorf((p.y - grid_min.y) * inv_cell);
        int cz = (int)floorf((p.z - grid_min.z) * inv_cell);

        best_d = 1.0e30f;
        int best_j = -1;
        for (int dx = -1; dx <= 1; dx++) {
            int x = cx + dx;
            if (x < 0 || x >= dimx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                int y = cy + dy;
                if (y < 0 || y >= dimy) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    int z = cz + dz;
                    if (z < 0 || z >= dimz) continue;
                    int cell = (x * dimy + y) * dimz + z;
                    int start = cell_start[cell];
                    int end = start + cell_count[cell];
                    for (int j = start; j < end; j++) {
                        Point3f q = tgt_sorted[j];
                        float dxp = p.x - q.x, dyp = p.y - q.y, dzp = p.z - q.z;
                        float d = dxp * dxp + dyp * dyp + dzp * dzp;
                        if (d < best_d) { best_d = d; best_j = j; }
                    }
                }
            }
        }

        if (best_j >= 0 && best_d <= max_d2) {
            Point3f q = tgt_sorted[best_j];
            Point3f n = nrm_sorted[best_j];
            if (n.x != 0.0f || n.y != 0.0f || n.z != 0.0f) {
                float ccx = p.y * n.z - p.z * n.y;
                float ccy = p.z * n.x - p.x * n.z;
                float ccz = p.x * n.y - p.y * n.x;
                a[0] = ccx; a[1] = ccy; a[2] = ccz; a[3] = n.x; a[4] = n.y; a[5] = n.z;
                b = -((double)(p.x - q.x) * n.x + (double)(p.y - q.y) * n.y + (double)(p.z - q.z) * n.z);
                valid = true;
            }
        }
    }

    /* Warp-shuffle reduce each of the 44 accumulator values across the 32
     * lanes, entirely in registers, then only lane 0 issues the global
     * atomic. All lanes must participate in __shfl_down_sync (inactive
     * threads contribute 0.0), which the uniform control flow above
     * (no early return) already guarantees. */
    unsigned mask = 0xffffffffu;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < 6; k++) {
        for (int l = 0; l < 6; l++) {
            double v = valid ? a[k] * a[l] : 0.0;
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
            if (lane == 0) atomicAdd(&acc[k * 6 + l], v);
        }
        double vb = valid ? a[k] * b : 0.0;
        for (int off = 16; off > 0; off >>= 1) vb += __shfl_down_sync(mask, vb, off);
        if (lane == 0) atomicAdd(&acc[36 + k], vb);
    }
    {
        double vc = valid ? 1.0 : 0.0;
        double vd = valid ? (double)best_d : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            vc += __shfl_down_sync(mask, vc, off);
            vd += __shfl_down_sync(mask, vd, off);
        }
        if (lane == 0) {
            atomicAdd(&acc[42], vc);
            atomicAdd(&acc[43], vd);
        }
    }
}

static void run_kernel_pass(const Point3f *d_src, int n_src, const Pose *T,
                            const Grid *grid, float max_d2,
                            double *d_acc, double h_acc[ACC_SIZE]) {
    Mat3f R;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            R.m[r * 3 + c] = (float)T->m[r * 4 + c];
    float3 t = make_float3((float)T->m[3], (float)T->m[7], (float)T->m[11]);
    float3 gmin = make_float3(grid->grid_min[0], grid->grid_min[1], grid->grid_min[2]);

    cudaMemset(d_acc, 0, ACC_SIZE * sizeof(double));
    int threads = 256;
    int blocks = (n_src + threads - 1) / threads;
    icp_point_to_plane_kernel<<<blocks, threads>>>(
        d_src, n_src, R, t,
        grid->tgt_sorted, grid->nrm_sorted, grid->cell_start, grid->cell_count,
        gmin, grid->inv_cell, grid->dim[0], grid->dim[1], grid->dim[2],
        max_d2, d_acc);
    cudaMemcpy(h_acc, d_acc, ACC_SIZE * sizeof(double), cudaMemcpyDeviceToHost);
}

int run_icp_point_to_plane(const Point3f *h_source, int n_source,
                            const Point3f *h_target, int n_target,
                            float max_corr_dist, int max_iterations,
                            const Pose *init, ICPResult *out) {
    if (n_source <= 0 || n_target <= 0) return 1;

    Point3f *d_source = NULL, *d_target = NULL, *d_target_normals = NULL;
    cudaMalloc(&d_source, (size_t)n_source * sizeof(Point3f));
    cudaMalloc(&d_target, (size_t)n_target * sizeof(Point3f));
    cudaMalloc(&d_target_normals, (size_t)n_target * sizeof(Point3f));
    cudaMemcpy(d_source, h_source, (size_t)n_source * sizeof(Point3f), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target, h_target, (size_t)n_target * sizeof(Point3f), cudaMemcpyHostToDevice);

    if (estimate_normals_range_image(d_target, n_target, d_target_normals) != 0) {
        cudaFree(d_source); cudaFree(d_target); cudaFree(d_target_normals);
        return 2;
    }

    float bbox_min[3], bbox_max[3];
    host_compute_bbox(h_target, n_target, bbox_min, bbox_max);

    Grid grid;
    memset(&grid, 0, sizeof(grid));
    if (build_grid(d_target, n_target, d_target_normals, bbox_min, bbox_max, max_corr_dist, &grid) != 0) {
        cudaFree(d_source); cudaFree(d_target); cudaFree(d_target_normals);
        return 3;
    }

    double *d_acc = NULL;
    cudaMalloc(&d_acc, ACC_SIZE * sizeof(double));
    double h_acc[ACC_SIZE];

    Pose T = init ? *init : pose_identity();
    float max_d2 = max_corr_dist * max_corr_dist;

    for (int iter = 0; iter < max_iterations; iter++) {
        run_kernel_pass(d_source, n_source, &T, &grid, max_d2, d_acc, h_acc);
        double n_inlier = h_acc[42];
        if (n_inlier < 6.0) break;

        double x[6];
        if (cholesky_solve_6x6(h_acc, h_acc + 36, x) != 0) break;

        double R_delta[9];
        rotvec_to_matrix(x, R_delta);
        double t_delta[3] = {x[3], x[4], x[5]};
        Pose T_delta = pose_from_Rt(R_delta, t_delta);
        T = pose_multiply(&T_delta, &T);
    }

    run_kernel_pass(d_source, n_source, &T, &grid, max_d2, d_acc, h_acc);
    double n_inlier = h_acc[42];
    out->transform = T;
    out->fitness = n_inlier / (double)n_source;
    out->rmse = (n_inlier > 0.0) ? sqrt(h_acc[43] / n_inlier) : 0.0;

    cudaError_t err = cudaGetLastError();
    int rc = 0;
    if (err != cudaSuccess) {
        fprintf(stderr, "run_icp_point_to_plane CUDA error: %s\n", cudaGetErrorString(err));
        rc = 4;
    }

    free_grid(&grid);
    cudaFree(d_source);
    cudaFree(d_target);
    cudaFree(d_target_normals);
    cudaFree(d_acc);
    return rc;
}
