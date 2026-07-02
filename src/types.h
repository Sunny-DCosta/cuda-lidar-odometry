#pragma once

/* Shared plain-data structs. Deliberately C-style: no classes, no
 * constructors, no templates -- these are used from both host and
 * device code and shared across .cu translation units. */

typedef struct {
    float x, y, z;
} Point3f;

/* Row-major 4x4 rigid transform. */
typedef struct {
    double m[16];
} Pose;

typedef struct {
    Point3f *points;   /* host or device pointer, depending on context */
    int count;
} PointCloud;

/* Row-major 3x3, passed by value into kernels (small POD, cheap). */
typedef struct {
    float m[9];
} Mat3f;

static inline Pose pose_identity(void) {
    Pose p;
    for (int i = 0; i < 16; i++) p.m[i] = 0.0;
    p.m[0] = p.m[5] = p.m[10] = p.m[15] = 1.0;
    return p;
}
