#include "normals.h"
#include "scratch.h"

#include <cuda_runtime.h>
#include <math.h>

/* HDL-64E (KITTI's sensor): 64 beams spanning roughly -24.8..+2.0 degrees
 * of elevation, spinning through a full 360 degree azimuth per scan. */
#define RI_ROWS 64
#define RI_COLS 2000
#define RI_PI 3.14159265358979323846f
#define RI_ELEV_MIN (-24.8f * RI_PI / 180.0f)
#define RI_ELEV_MAX (2.0f * RI_PI / 180.0f)

__global__ void build_range_image_kernel(const Point3f *pts, int n, int *range_image) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    Point3f p = pts[i];
    float range_xy = sqrtf(p.x * p.x + p.y * p.y);
    float elev = atan2f(p.z, range_xy);
    float azim = atan2f(p.y, p.x); /* [-pi, pi] */

    float erel = (elev - RI_ELEV_MIN) / (RI_ELEV_MAX - RI_ELEV_MIN);
    int row = (int)(erel * (RI_ROWS - 1) + 0.5f);
    row = row < 0 ? 0 : (row >= RI_ROWS ? RI_ROWS - 1 : row);

    float arel = (azim + RI_PI) / (2.0f * RI_PI);
    int col = (int)(arel * RI_COLS);
    col = col < 0 ? 0 : (col >= RI_COLS ? RI_COLS - 1 : col);

    atomicExch(&range_image[row * RI_COLS + col], i);
}

__global__ void estimate_normals_kernel(const Point3f *pts, const int *range_image,
                                         Point3f *out_normals) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= RI_ROWS || col >= RI_COLS) return;
    if (row == 0 || row == RI_ROWS - 1) return; /* need both vertical neighbors */

    int idx = range_image[row * RI_COLS + col];
    if (idx < 0) return;

    int col_prev = (col - 1 + RI_COLS) % RI_COLS;
    int col_next = (col + 1) % RI_COLS;
    int idx_cprev = range_image[row * RI_COLS + col_prev];
    int idx_cnext = range_image[row * RI_COLS + col_next];
    int idx_rprev = range_image[(row - 1) * RI_COLS + col];
    int idx_rnext = range_image[(row + 1) * RI_COLS + col];
    if (idx_cprev < 0 || idx_cnext < 0 || idx_rprev < 0 || idx_rnext < 0) return;

    Point3f a = pts[idx_cnext], b = pts[idx_cprev];
    Point3f c = pts[idx_rnext], d = pts[idx_rprev];
    float tx1 = a.x - b.x, ty1 = a.y - b.y, tz1 = a.z - b.z;
    float tx2 = c.x - d.x, ty2 = c.y - d.y, tz2 = c.z - d.z;

    float nx = ty1 * tz2 - tz1 * ty2;
    float ny = tz1 * tx2 - tx1 * tz2;
    float nz = tx1 * ty2 - ty1 * tx2;
    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len < 1e-6f) return; /* near-degenerate (collinear) local geometry */

    out_normals[idx].x = nx / len;
    out_normals[idx].y = ny / len;
    out_normals[idx].z = nz / len;
}

int estimate_normals_range_image(const Point3f *d_points, int n, Point3f *d_out_normals) {
    if (n <= 0) return 1;

    static Scratch s_range_image; /* process-lifetime, fixed size */
    size_t ri_bytes = (size_t)RI_ROWS * RI_COLS * sizeof(int);
    int *d_range_image = (int *)scratch_get(&s_range_image, ri_bytes);
    if (!d_range_image) return 2;
    cudaMemset(d_range_image, 0xFF, ri_bytes); /* all-1-bits == -1 == "empty" */
    cudaMemset(d_out_normals, 0, (size_t)n * sizeof(Point3f));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    build_range_image_kernel<<<blocks, threads>>>(d_points, n, d_range_image);

    dim3 block2(32, 8);
    dim3 grid2((RI_COLS + block2.x - 1) / block2.x, (RI_ROWS + block2.y - 1) / block2.y);
    estimate_normals_kernel<<<grid2, block2>>>(d_points, d_range_image, d_out_normals);

    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}
