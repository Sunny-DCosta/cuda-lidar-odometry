#include "icp_point_to_point.h"
#include "spatial_grid.h"
#include "linalg.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* Accumulator layout in the 17-double reduction buffer:
 *   [0:3)  sum_p        (current-pose-transformed source, inliers only)
 *   [3:6)  sum_q        (matched target points, inliers only)
 *   [6:15) sum_outer    (row-major 3x3: sum_i p_i (x) q_i)
 *   [15]   inlier_count
 *   [16]   sum_sq_dist  (for RMSE)
 */
#define ACC_SIZE 17

__global__ void icp_point_to_point_kernel(
    const Point3f *src, int n_src,
    Mat3f R, float3 t,
    const Point3f *tgt_sorted, const int *cell_start, const int *cell_count,
    float3 grid_min, float inv_cell, int dimx, int dimy, int dimz,
    float max_d2,
    double *acc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_src) return;

    Point3f s = src[i];
    float3 p;
    p.x = R.m[0] * s.x + R.m[1] * s.y + R.m[2] * s.z + t.x;
    p.y = R.m[3] * s.x + R.m[4] * s.y + R.m[5] * s.z + t.y;
    p.z = R.m[6] * s.x + R.m[7] * s.y + R.m[8] * s.z + t.z;

    int cx = (int)floorf((p.x - grid_min.x) * inv_cell);
    int cy = (int)floorf((p.y - grid_min.y) * inv_cell);
    int cz = (int)floorf((p.z - grid_min.z) * inv_cell);

    float best_d = 1.0e30f;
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
        atomicAdd(&acc[0], (double)p.x);
        atomicAdd(&acc[1], (double)p.y);
        atomicAdd(&acc[2], (double)p.z);
        atomicAdd(&acc[3], (double)q.x);
        atomicAdd(&acc[4], (double)q.y);
        atomicAdd(&acc[5], (double)q.z);
        double pv[3] = {(double)p.x, (double)p.y, (double)p.z};
        double qv[3] = {(double)q.x, (double)q.y, (double)q.z};
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                atomicAdd(&acc[6 + r * 3 + c], pv[r] * qv[c]);
        atomicAdd(&acc[15], 1.0);
        atomicAdd(&acc[16], (double)best_d);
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
    icp_point_to_point_kernel<<<blocks, threads>>>(
        d_src, n_src, R, t,
        grid->tgt_sorted, grid->cell_start, grid->cell_count,
        gmin, grid->inv_cell, grid->dim[0], grid->dim[1], grid->dim[2],
        max_d2, d_acc);
    cudaMemcpy(h_acc, d_acc, ACC_SIZE * sizeof(double), cudaMemcpyDeviceToHost);
}

int run_icp_point_to_point(const Point3f *h_source, int n_source,
                            const Point3f *h_target, int n_target,
                            float max_corr_dist, int max_iterations,
                            const Pose *init, ICPResult *out) {
    if (n_source <= 0 || n_target <= 0) return 1;

    Point3f *d_source = NULL, *d_target = NULL;
    cudaMalloc(&d_source, (size_t)n_source * sizeof(Point3f));
    cudaMalloc(&d_target, (size_t)n_target * sizeof(Point3f));
    cudaMemcpy(d_source, h_source, (size_t)n_source * sizeof(Point3f), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target, h_target, (size_t)n_target * sizeof(Point3f), cudaMemcpyHostToDevice);

    float bbox_min[3], bbox_max[3];
    host_compute_bbox(h_target, n_target, bbox_min, bbox_max);

    Grid grid;
    memset(&grid, 0, sizeof(grid));
    if (build_grid(d_target, n_target, NULL, bbox_min, bbox_max, max_corr_dist, &grid) != 0) {
        cudaFree(d_source);
        cudaFree(d_target);
        return 2;
    }

    double *d_acc = NULL;
    cudaMalloc(&d_acc, ACC_SIZE * sizeof(double));
    double h_acc[ACC_SIZE];

    Pose T = init ? *init : pose_identity();
    float max_d2 = max_corr_dist * max_corr_dist;

    for (int iter = 0; iter < max_iterations; iter++) {
        run_kernel_pass(d_source, n_source, &T, &grid, max_d2, d_acc, h_acc);
        double n_inlier = h_acc[15];
        if (n_inlier < 6.0) break;

        double cp[3] = {h_acc[0] / n_inlier, h_acc[1] / n_inlier, h_acc[2] / n_inlier};
        double cq[3] = {h_acc[3] / n_inlier, h_acc[4] / n_inlier, h_acc[5] / n_inlier};
        double H[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                H[r * 3 + c] = h_acc[6 + r * 3 + c] - n_inlier * cp[r] * cq[c];

        double R[9];
        kabsch_rotation(H, R);
        double t[3];
        for (int r = 0; r < 3; r++) {
            double s = 0.0;
            for (int c = 0; c < 3; c++) s += R[r * 3 + c] * cp[c];
            t[r] = cq[r] - s;
        }

        Pose T_delta = pose_from_Rt(R, t);
        T = pose_multiply(&T_delta, &T);
    }

    /* Final pass at the converged pose for fitness/RMSE. */
    run_kernel_pass(d_source, n_source, &T, &grid, max_d2, d_acc, h_acc);
    double n_inlier = h_acc[15];
    out->transform = T;
    out->fitness = n_inlier / (double)n_source;
    out->rmse = (n_inlier > 0.0) ? sqrt(h_acc[16] / n_inlier) : 0.0;

    cudaError_t err = cudaGetLastError();
    int rc = 0;
    if (err != cudaSuccess) {
        fprintf(stderr, "run_icp_point_to_point CUDA error: %s\n", cudaGetErrorString(err));
        rc = 3;
    }

    free_grid(&grid);
    cudaFree(d_source);
    cudaFree(d_target);
    cudaFree(d_acc);
    return rc;
}
