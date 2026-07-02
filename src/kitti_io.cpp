#include "kitti_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int kitti_load_velodyne_bin(const char *path, Point3f **out_points, int *out_count) {
    FILE *f = fopen(path, "rb");
    if (!f) return 1;

    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 1; }
    long size = ftell(f);
    if (size < 0 || size % (4 * sizeof(float)) != 0) { fclose(f); return 1; }
    rewind(f);

    int n = (int)(size / (4 * sizeof(float)));
    float *raw = (float *)malloc((size_t)size);
    if (!raw) { fclose(f); return 1; }

    size_t read = fread(raw, 1, (size_t)size, f);
    fclose(f);
    if (read != (size_t)size) { free(raw); return 1; }

    Point3f *pts = (Point3f *)malloc((size_t)n * sizeof(Point3f));
    if (!pts) { free(raw); return 1; }
    for (int i = 0; i < n; i++) {
        pts[i].x = raw[i * 4 + 0];
        pts[i].y = raw[i * 4 + 1];
        pts[i].z = raw[i * 4 + 2];
        /* raw[i*4+3] is reflectance intensity -- unused here */
    }
    free(raw);

    *out_points = pts;
    *out_count = n;
    return 0;
}

int kitti_load_calib_tr(const char *calib_path, Pose *out_tr) {
    FILE *f = fopen(calib_path, "r");
    if (!f) return 1;

    char line[1024];
    double v[12];
    int found = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Tr:", 3) == 0) {
            int n = sscanf(line + 3, "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                           &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                           &v[6], &v[7], &v[8], &v[9], &v[10], &v[11]);
            found = (n == 12);
            break;
        }
    }
    fclose(f);
    if (!found) return 1;

    *out_tr = pose_identity();
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++)
            out_tr->m[r * 4 + c] = v[r * 4 + c];
    return 0;
}

int kitti_write_poses(const char *path, const Pose *poses, int count) {
    FILE *f = fopen(path, "w");
    if (!f) return 1;
    for (int i = 0; i < count; i++) {
        const double *m = poses[i].m;
        fprintf(f, "%.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e\n",
                m[0], m[1], m[2], m[3],
                m[4], m[5], m[6], m[7],
                m[8], m[9], m[10], m[11]);
    }
    fclose(f);
    return 0;
}
