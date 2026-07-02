#pragma once

#include <float.h>
#include "types.h"

static inline void host_compute_bbox(const Point3f *pts, int n, float out_min[3], float out_max[3]) {
    out_min[0] = out_min[1] = out_min[2] = FLT_MAX;
    out_max[0] = out_max[1] = out_max[2] = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        float v[3] = {pts[i].x, pts[i].y, pts[i].z};
        for (int k = 0; k < 3; k++) {
            if (v[k] < out_min[k]) out_min[k] = v[k];
            if (v[k] > out_max[k]) out_max[k] = v[k];
        }
    }
}
