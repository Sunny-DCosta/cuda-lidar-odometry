#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "types.h"
#include "kitti_io.h"
#include "icp_point_to_point.h"
#include "icp_point_to_plane.h"
#include "icp_point_to_plane_graph.h"
#include "linalg.h"
#include "util.h"

#define MAX_ICP_ITERATIONS 30
#define MAX_CORR_DIST 1.0f /* meters; KITTI frame-to-frame motion is ~1-2m */

typedef int (*ICPFunc)(const Point3f *, int, const Point3f *, int,
                       float, int, const Pose *, ICPResult *);

static int check_cuda_device(void) {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        fprintf(stderr, "no CUDA device found: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    return 0;
}

static void print_pose(const Pose *p, const char *label) {
    printf("%s:\n", label);
    for (int r = 0; r < 4; r++) {
        printf("  %.6f %.6f %.6f %.6f\n",
               p->m[r * 4 + 0], p->m[r * 4 + 1], p->m[r * 4 + 2], p->m[r * 4 + 3]);
    }
}

/* Frame-pair test mode: loads two consecutive KITTI frames, runs ICP,
 * and prints the resulting transform + quality metrics. The
 * point-to-point path is cross-validated exactly against Open3D in
 * eval/validate_pair.py. */
static int run_pair_test(const char *seq_dir, ICPFunc icp_fn) {
    char path0[1024], path1[1024];
    snprintf(path0, sizeof(path0), "%s/velodyne/000000.bin", seq_dir);
    snprintf(path1, sizeof(path1), "%s/velodyne/000001.bin", seq_dir);

    Point3f *frame0 = NULL, *frame1 = NULL;
    int n0 = 0, n1 = 0;
    if (kitti_load_velodyne_bin(path0, &frame0, &n0) != 0) {
        fprintf(stderr, "failed to load %s\n", path0);
        return 1;
    }
    if (kitti_load_velodyne_bin(path1, &frame1, &n1) != 0) {
        fprintf(stderr, "failed to load %s\n", path1);
        free(frame0);
        return 1;
    }
    printf("frame 0: %d points, frame 1: %d points\n", n0, n1);

    ICPResult result;
    memset(&result, 0, sizeof(result));
    Pose init = pose_identity();

    int rc = icp_fn(frame1, n1, frame0, n0, MAX_CORR_DIST, MAX_ICP_ITERATIONS, &init, &result);
    free(frame0);
    free(frame1);
    if (rc != 0) {
        fprintf(stderr, "ICP failed, rc=%d\n", rc);
        return 1;
    }

    printf("fitness: %.4f\n", result.fitness);
    printf("inlier RMSE: %.6f m\n", result.rmse);
    print_pose(&result.transform, "T_rel (frame1 -> frame0)");
    return 0;
}

/* Full-sequence mode: chains ICP over every consecutive frame pair into
 * a trajectory, converts from the Velodyne frame to the camera frame
 * KITTI's ground truth uses (T_cam = Tr @ T_velo @ Tr^-1), and writes
 * the result in KITTI pose-file format for evo-based ATE/RPE eval. */
static int run_full_sequence(const char *seq_dir, const char *calib_path,
                             const char *out_poses_path, int n_frames, ICPFunc icp_fn) {
    Pose Tr;
    if (kitti_load_calib_tr(calib_path, &Tr) != 0) {
        fprintf(stderr, "failed to load Tr from %s\n", calib_path);
        return 1;
    }
    Pose Tr_inv = pose_invert_rigid(&Tr);

    Pose *global_velo = (Pose *)malloc((size_t)n_frames * sizeof(Pose));
    Pose *global_cam = (Pose *)malloc((size_t)n_frames * sizeof(Pose));
    global_velo[0] = pose_identity();
    global_cam[0] = pose_identity();

    char path[1024];
    snprintf(path, sizeof(path), "%s/velodyne/%06d.bin", seq_dir, 0);
    Point3f *cur = NULL;
    int n_cur = 0;
    if (kitti_load_velodyne_bin(path, &cur, &n_cur) != 0) {
        fprintf(stderr, "failed to load %s\n", path);
        free(global_velo);
        free(global_cam);
        return 1;
    }

    double total_ms = 0.0;
    for (int i = 0; i < n_frames - 1; i++) {
        snprintf(path, sizeof(path), "%s/velodyne/%06d.bin", seq_dir, i + 1);
        Point3f *nxt = NULL;
        int n_nxt = 0;
        if (kitti_load_velodyne_bin(path, &nxt, &n_nxt) != 0) {
            fprintf(stderr, "failed to load %s\n", path);
            free(cur);
            free(global_velo);
            free(global_cam);
            return 1;
        }

        ICPResult result;
        memset(&result, 0, sizeof(result));
        Pose init = pose_identity();

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        int rc = icp_fn(nxt, n_nxt, cur, n_cur, MAX_CORR_DIST, MAX_ICP_ITERATIONS, &init, &result);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        total_ms += ms;

        if (rc != 0) {
            fprintf(stderr, "ICP failed at pair (%d,%d), rc=%d\n", i, i + 1, rc);
            free(cur);
            free(nxt);
            free(global_velo);
            free(global_cam);
            return 1;
        }

        global_velo[i + 1] = pose_multiply(&global_velo[i], &result.transform);
        Pose tmp = pose_multiply(&Tr, &global_velo[i + 1]);
        global_cam[i + 1] = pose_multiply(&tmp, &Tr_inv);

        if ((i + 1) % 25 == 0 || i + 1 == n_frames - 1) {
            printf("  pair %d/%d: fitness %.4f  rmse %.4f m  (%.1f ms)\n",
                   i + 1, n_frames - 1, result.fitness, result.rmse, ms);
        }

        free(cur);
        cur = nxt;
        n_cur = n_nxt;
    }
    free(cur);

    printf("\nmean ICP time: %.2f ms/pair over %d pairs (%.1f pairs/sec)\n",
           total_ms / (n_frames - 1), n_frames - 1,
           1000.0 * (n_frames - 1) / total_ms);

    int rc = kitti_write_poses(out_poses_path, global_cam, n_frames);
    free(global_velo);
    free(global_cam);
    if (rc != 0) {
        fprintf(stderr, "failed to write %s\n", out_poses_path);
        return 1;
    }
    printf("wrote trajectory to %s\n", out_poses_path);
    return 0;
}

int main(int argc, char **argv) {
    if (check_cuda_device() != 0) return 1;

    int argi = 1;
    ICPFunc icp_fn = run_icp_point_to_plane;
    const char *mode_name = "point-to-plane";
    if (argc > argi && strcmp(argv[argi], "--point-to-point") == 0) {
        icp_fn = run_icp_point_to_point;
        mode_name = "point-to-point";
        argi++;
    } else if (argc > argi && strcmp(argv[argi], "--point-to-plane") == 0) {
        argi++;
    } else if (argc > argi && strcmp(argv[argi], "--point-to-plane-graph") == 0) {
        icp_fn = run_icp_point_to_plane_graph;
        mode_name = "point-to-plane-graph (on-device solve + CUDA Graph)";
        argi++;
    }
    printf("ICP mode: %s\n", mode_name);

    if (argc > argi && strcmp(argv[argi], "--pair-test") == 0) {
        const char *seq_dir = argc > argi + 1 ? argv[argi + 1] : "../data/kitti/dataset/sequences/04";
        return run_pair_test(seq_dir, icp_fn);
    }

    const char *seq_dir = argc > argi ? argv[argi] : "../data/kitti/dataset/sequences/04";
    const char *calib_path = argc > argi + 1 ? argv[argi + 1] : "../data/kitti/dataset/sequences/04/calib.txt";
    const char *out_path = argc > argi + 2 ? argv[argi + 2] : "../results/traj_04.txt";
    int n_frames = argc > argi + 3 ? atoi(argv[argi + 3]) : 271;

    return run_full_sequence(seq_dir, calib_path, out_path, n_frames, icp_fn);
}
