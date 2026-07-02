#include "icp_point_to_plane_graph.h"
#include "spatial_grid.h"
#include "normals.h"
#include "linalg.h"
#include "util.h"

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#define ACC_SIZE 44
#define MAX_SRC_POINTS 200000 /* fixed launch bound so the same graph
                                * replays for every pair in a sequence --
                                * comfortably above any KITTI scan size */

/* Identical correspondence search + warp-shuffle reduction as
 * icp_point_to_plane.cu's kernel, but reads the current pose from a
 * device-resident buffer (T_dev, row-major 4x4) instead of taking it by
 * value -- so the pose update, computed on-device below, never has to
 * round-trip through the host between iterations. */
__global__ void icp_ptp_graph_kernel(
    const Point3f *src, int n_src,
    const double *T_dev,
    const Point3f *tgt_sorted, const Point3f *nrm_sorted,
    const int *cell_start, const int *cell_count,
    float3 grid_min, float inv_cell, int dimx, int dimy, int dimz,
    float max_d2,
    double *acc)
{
    Mat3f R;
    float3 t;
    R.m[0] = (float)T_dev[0];  R.m[1] = (float)T_dev[1];  R.m[2] = (float)T_dev[2];
    R.m[3] = (float)T_dev[4];  R.m[4] = (float)T_dev[5];  R.m[5] = (float)T_dev[6];
    R.m[6] = (float)T_dev[8];  R.m[7] = (float)T_dev[9];  R.m[8] = (float)T_dev[10];
    t.x = (float)T_dev[3]; t.y = (float)T_dev[7]; t.z = (float)T_dev[11];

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

/* Applies the 6-DoF solve result (acc[36:42], overwritten in-place by
 * cusolverDnDpotrs) to T_dev: Rodrigues rotation + pose compose, all in
 * a single thread -- this is a handful of scalar flops, not worth more
 * parallelism, but doing it on-device is what lets the whole iteration
 * skip the host entirely. */
__global__ void apply_pose_update_kernel(double *T_dev, const double *x, const double *n_inlier_ptr) {
    if (n_inlier_ptr[0] < 6.0) return; /* degenerate iteration: leave T unchanged */

    double w[3] = {x[0], x[1], x[2]};
    double theta = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double R[9];
    if (theta < 1e-12) {
        R[0] = 1; R[1] = 0; R[2] = 0;
        R[3] = 0; R[4] = 1; R[5] = 0;
        R[6] = 0; R[7] = 0; R[8] = 1;
    } else {
        double k[3] = {w[0] / theta, w[1] / theta, w[2] / theta};
        double K[9] = {0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0};
        double K2[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) {
                double s = 0.0;
                for (int m = 0; m < 3; m++) s += K[r * 3 + m] * K[m * 3 + c];
                K2[r * 3 + c] = s;
            }
        double sn = sin(theta), cs = 1.0 - cos(theta);
        for (int idx = 0; idx < 9; idx++) {
            double eye = (idx == 0 || idx == 4 || idx == 8) ? 1.0 : 0.0;
            R[idx] = eye + sn * K[idx] + cs * K2[idx];
        }
    }
    double t[3] = {x[3], x[4], x[5]};

    double T_delta[16];
    for (int i = 0; i < 16; i++) T_delta[i] = (i == 0 || i == 5 || i == 10 || i == 15) ? 1.0 : 0.0;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) T_delta[r * 4 + c] = R[r * 3 + c];
        T_delta[r * 4 + 3] = t[r];
    }

    double T_new[16];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += T_delta[r * 4 + k] * T_dev[k * 4 + c];
            T_new[r * 4 + c] = s;
        }
    for (int i = 0; i < 16; i++) T_dev[i] = T_new[i];
}

static cusolverDnHandle_t g_solver = NULL;
static double *g_work = NULL;
static int g_lwork = 0;
static int *g_info = NULL;

static void ensure_solver(cudaStream_t stream) {
    if (g_solver) { cusolverDnSetStream(g_solver, stream); return; }
    cusolverDnCreate(&g_solver);
    cusolverDnSetStream(g_solver, stream);
    cudaMalloc(&g_info, sizeof(int));
    double dummy[36];
    cusolverDnDpotrf_bufferSize(g_solver, CUBLAS_FILL_MODE_LOWER, 6, dummy, 6, &g_lwork);
    cudaMalloc(&g_work, (size_t)g_lwork * sizeof(double));
}

int run_icp_point_to_plane_graph(const Point3f *h_source, int n_source,
                                  const Point3f *h_target, int n_target,
                                  float max_corr_dist, int max_iterations,
                                  const Pose *init, ICPResult *out) {
    if (n_source <= 0 || n_target <= 0 || n_source > MAX_SRC_POINTS) return 1;

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    ensure_solver(stream);

    Point3f *d_source = NULL, *d_target = NULL, *d_target_normals = NULL;
    cudaMalloc(&d_source, (size_t)n_source * sizeof(Point3f));
    cudaMalloc(&d_target, (size_t)n_target * sizeof(Point3f));
    cudaMalloc(&d_target_normals, (size_t)n_target * sizeof(Point3f));
    cudaMemcpyAsync(d_source, h_source, (size_t)n_source * sizeof(Point3f), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_target, h_target, (size_t)n_target * sizeof(Point3f), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    if (estimate_normals_range_image(d_target, n_target, d_target_normals) != 0) {
        cudaFree(d_source); cudaFree(d_target); cudaFree(d_target_normals);
        cudaStreamDestroy(stream);
        return 2;
    }

    float bbox_min[3], bbox_max[3];
    host_compute_bbox(h_target, n_target, bbox_min, bbox_max);

    Grid grid;
    memset(&grid, 0, sizeof(grid));
    if (build_grid(d_target, n_target, d_target_normals, bbox_min, bbox_max, max_corr_dist, &grid) != 0) {
        cudaFree(d_source); cudaFree(d_target); cudaFree(d_target_normals);
        cudaStreamDestroy(stream);
        return 3;
    }

    double *d_acc = NULL, *d_T = NULL;
    cudaMalloc(&d_acc, ACC_SIZE * sizeof(double));
    cudaMalloc(&d_T, 16 * sizeof(double));
    Pose T0 = init ? *init : pose_identity();
    cudaMemcpyAsync(d_T, T0.m, 16 * sizeof(double), cudaMemcpyHostToDevice, stream);

    float3 gmin = make_float3(grid.grid_min[0], grid.grid_min[1], grid.grid_min[2]);
    float max_d2 = max_corr_dist * max_corr_dist;
    int threads = 256;
    int blocks = (n_source + threads - 1) / threads;

    /* Capture the full iteration body -- NN+reduction kernel, on-device
     * Cholesky solve, pose-update kernel -- as a single graph, then
     * replay it max_iterations times with zero host synchronization in
     * between. cuSOLVER calls are stream-capturable like any other GPU
     * work as of CUDA 11+. */
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    cudaMemsetAsync(d_acc, 0, ACC_SIZE * sizeof(double), stream);
    icp_ptp_graph_kernel<<<blocks, threads, 0, stream>>>(
        d_source, n_source, d_T,
        grid.tgt_sorted, grid.nrm_sorted, grid.cell_start, grid.cell_count,
        gmin, grid.inv_cell, grid.dim[0], grid.dim[1], grid.dim[2],
        max_d2, d_acc);
    cusolverDnDpotrf(g_solver, CUBLAS_FILL_MODE_LOWER, 6, d_acc, 6, g_work, g_lwork, g_info);
    cusolverDnDpotrs(g_solver, CUBLAS_FILL_MODE_LOWER, 6, 1, d_acc, 6, d_acc + 36, 6, g_info);
    apply_pose_update_kernel<<<1, 1, 0, stream>>>(d_T, d_acc + 36, d_acc + 42);

    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

    for (int iter = 0; iter < max_iterations; iter++) {
        cudaGraphLaunch(graph_exec, stream);
    }

    /* Final pass (outside the graph) at the converged pose for fitness/RMSE. */
    cudaMemsetAsync(d_acc, 0, ACC_SIZE * sizeof(double), stream);
    icp_ptp_graph_kernel<<<blocks, threads, 0, stream>>>(
        d_source, n_source, d_T,
        grid.tgt_sorted, grid.nrm_sorted, grid.cell_start, grid.cell_count,
        gmin, grid.inv_cell, grid.dim[0], grid.dim[1], grid.dim[2],
        max_d2, d_acc);

    double h_acc[ACC_SIZE];
    Pose T_final;
    cudaMemcpyAsync(h_acc, d_acc, ACC_SIZE * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(T_final.m, d_T, 16 * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    out->transform = T_final;
    out->fitness = h_acc[42] / (double)n_source;
    out->rmse = (h_acc[42] > 0.0) ? sqrt(h_acc[43] / h_acc[42]) : 0.0;

    cudaError_t err = cudaGetLastError();
    int rc = 0;
    if (err != cudaSuccess) {
        fprintf(stderr, "run_icp_point_to_plane_graph CUDA error: %s\n", cudaGetErrorString(err));
        rc = 4;
    }

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    free_grid(&grid);
    cudaFree(d_source);
    cudaFree(d_target);
    cudaFree(d_target_normals);
    cudaFree(d_acc);
    cudaFree(d_T);
    cudaStreamDestroy(stream);
    return rc;
}
