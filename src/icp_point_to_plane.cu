#include "icp_point_to_plane.h"
#include "spatial_grid.h"
#include "normals.h"
#include "linalg.h"
#include "util.h"
#include "scratch.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* Accumulator layout exploits that A^T A is symmetric: only the 21
 * lower-triangle entries are accumulated (tri index k*(k+1)/2 + l for
 * k >= l), the host mirrors them back into a full 6x6 before the solve.
 * [0:21) = A^T A lower triangle | [21:27) = A^T b | [27] = inlier count |
 * [28] = sum of squared inlier distances. Cuts reduced values from 44
 * to 29 (-34% shuffle + atomic work) with bit-identical results. */
#define ACC_SIZE 29

/* Swept 128/256/512 on the RTX 4060 (stage 5 of the optimization pass). */
#ifndef ICP_BLOCK_SIZE
#define ICP_BLOCK_SIZE 128
#endif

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
    const Point3f *__restrict__ src, int n_src,
    Mat3f R, float3 t,
    const Point3f *__restrict__ tgt_sorted, const Point3f *__restrict__ nrm_sorted,
    const int *__restrict__ cell_start,
    float3 grid_min, float inv_cell, int dimx, int dimy, int dimz,
    float max_d2,
    double *__restrict__ acc)
{
    /* The reduction runs in FP32: consumer Ada (RTX 4060, sm_89) executes
     * FP64 at 1/64th the FP32 rate, and the original all-double reduction
     * put 21 fp64 multiplies plus ~145 fp64 shuffle-adds on every lane's
     * critical path. Inputs are float32 anyway; a warp-level partial sum
     * of <=32 well-scaled values loses no meaningful precision, and the
     * global accumulation (where magnitudes actually grow) stays fp64. */
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = false;
    float a[6] = {0, 0, 0, 0, 0, 0};
    float b = 0.0f;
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
                    int end = cell_start[cell + 1];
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
                b = -((p.x - q.x) * n.x + (p.y - q.y) * n.y + (p.z - q.z) * n.z);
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
        for (int l = 0; l <= k; l++) { /* lower triangle only -- A^T A is symmetric */
            float v = valid ? a[k] * a[l] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
            if (lane == 0) atomicAdd(&acc[k * (k + 1) / 2 + l], (double)v);
        }
        float vb = valid ? a[k] * b : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vb += __shfl_down_sync(mask, vb, off);
        if (lane == 0) atomicAdd(&acc[21 + k], (double)vb);
    }
    {
        float vc = valid ? 1.0f : 0.0f;
        float vd = valid ? best_d : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            vc += __shfl_down_sync(mask, vc, off);
            vd += __shfl_down_sync(mask, vd, off);
        }
        if (lane == 0) {
            atomicAdd(&acc[27], (double)vc);
            atomicAdd(&acc[28], (double)vd);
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
    int threads = ICP_BLOCK_SIZE;
    int blocks = (n_src + threads - 1) / threads;
    icp_point_to_plane_kernel<<<blocks, threads>>>(
        d_src, n_src, R, t,
        grid->tgt_sorted, grid->nrm_sorted, grid->cell_start,
        gmin, grid->inv_cell, grid->dim[0], grid->dim[1], grid->dim[2],
        max_d2, d_acc);
    cudaMemcpy(h_acc, d_acc, ACC_SIZE * sizeof(double), cudaMemcpyDeviceToHost);
}

/* Mirrors the 21 accumulated lower-triangle entries into a full,
 * symmetric row-major 6x6 for the Cholesky solve. */
static void expand_tri_to_full(const double tri[21], double ata[36]) {
    for (int k = 0; k < 6; k++)
        for (int l = 0; l <= k; l++) {
            double v = tri[k * (k + 1) / 2 + l];
            ata[k * 6 + l] = v;
            ata[l * 6 + k] = v;
        }
}

/* All device buffers are process-lifetime scratch (see scratch.h) --
 * this function runs once per frame pair, and the per-pair
 * cudaMalloc/cudaFree churn was a measurable slice of wall time. */
static Scratch s_source, s_source_sorted, s_target, s_target_normals, s_acc;

int run_icp_point_to_plane(const Point3f *h_source, int n_source,
                            const Point3f *h_target, int n_target,
                            float max_corr_dist, int max_iterations,
                            const Pose *init, ICPResult *out) {
    if (n_source <= 0 || n_target <= 0) return 1;

    Point3f *d_source = (Point3f *)scratch_get(&s_source, (size_t)n_source * sizeof(Point3f));
    Point3f *d_target = (Point3f *)scratch_get(&s_target, (size_t)n_target * sizeof(Point3f));
    Point3f *d_target_normals = (Point3f *)scratch_get(&s_target_normals, (size_t)n_target * sizeof(Point3f));
    if (!d_source || !d_target || !d_target_normals) return 2;
    cudaMemcpy(d_source, h_source, (size_t)n_source * sizeof(Point3f), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target, h_target, (size_t)n_target * sizeof(Point3f), cudaMemcpyHostToDevice);

    if (estimate_normals_range_image(d_target, n_target, d_target_normals) != 0) return 2;

    float bbox_min[3], bbox_max[3];
    host_compute_bbox(h_target, n_target, bbox_min, bbox_max);

    Grid grid;
    memset(&grid, 0, sizeof(grid));
    if (build_grid(d_target, n_target, d_target_normals, bbox_min, bbox_max, max_corr_dist, &grid) != 0)
        return 3;

    /* Spatially sort the source cloud too (by its cell in the target's
     * grid) so warps process neighboring query points together -- the
     * divergence fix the ncu profiles pointed at (24.3/32 active threads
     * per warp from variable per-cell trip counts). */
    Point3f *d_source_sorted = (Point3f *)scratch_get(&s_source_sorted, (size_t)n_source * sizeof(Point3f));
    if (!d_source_sorted || reorder_points_by_cell(d_source, n_source, &grid, d_source_sorted) != 0)
        return 4;

    double *d_acc = (double *)scratch_get(&s_acc, ACC_SIZE * sizeof(double));
    if (!d_acc) return 2;
    double h_acc[ACC_SIZE];

    Pose T = init ? *init : pose_identity();
    float max_d2 = max_corr_dist * max_corr_dist;

    for (int iter = 0; iter < max_iterations; iter++) {
        run_kernel_pass(d_source_sorted, n_source, &T, &grid, max_d2, d_acc, h_acc);
        double n_inlier = h_acc[27];
        if (n_inlier < 6.0) break;

        double ata[36], x[6];
        expand_tri_to_full(h_acc, ata);
        if (cholesky_solve_6x6(ata, h_acc + 21, x) != 0) break;

        double R_delta[9];
        rotvec_to_matrix(x, R_delta);
        double t_delta[3] = {x[3], x[4], x[5]};
        Pose T_delta = pose_from_Rt(R_delta, t_delta);
        T = pose_multiply(&T_delta, &T);
    }

    run_kernel_pass(d_source_sorted, n_source, &T, &grid, max_d2, d_acc, h_acc);
    double n_inlier = h_acc[27];
    out->transform = T;
    out->fitness = n_inlier / (double)n_source;
    out->rmse = (n_inlier > 0.0) ? sqrt(h_acc[28] / n_inlier) : 0.0;

    cudaError_t err = cudaGetLastError();
    int rc = 0;
    if (err != cudaSuccess) {
        fprintf(stderr, "run_icp_point_to_plane CUDA error: %s\n", cudaGetErrorString(err));
        rc = 4;
    }

    return rc; /* all buffers are persistent scratch; nothing to free */
}
