#pragma once

#include <math.h>
#include <string.h>
#include "types.h"

/* Small host-side linear algebra: rigid-pose composition, and a
 * hand-rolled Kabsch solver (rotation from a 3x3 point-correlation
 * matrix) built on a cyclic Jacobi eigensolver for symmetric 3x3
 * matrices. All matrices here are row-major double[9] / double[16].
 * Deliberately no external dependency -- this problem is small enough
 * (called ~30x per frame pair, on 3x3/4x4 data) that hand-rolling it is
 * simpler and more transparent than pulling in a linear-algebra library
 * for it, the same reasoning that kept the point-to-plane 6x6 solve off
 * a GPU kernel in the earlier Warp version. */

static inline Pose pose_multiply(const Pose *a, const Pose *b) {
    Pose r;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += a->m[i * 4 + k] * b->m[k * 4 + j];
            r.m[i * 4 + j] = s;
        }
    }
    return r;
}

static inline Pose pose_from_Rt(const double R[9], const double t[3]) {
    Pose p = pose_identity();
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) p.m[r * 4 + c] = R[r * 3 + c];
        p.m[r * 4 + 3] = t[r];
    }
    return p;
}

static inline Pose pose_invert_rigid(const Pose *p) {
    /* [R t; 0 1]^-1 = [R^T  -R^T t; 0 1] */
    double R[9], t[3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) R[r * 3 + c] = p->m[r * 4 + c];
        t[r] = p->m[r * 4 + 3];
    }
    double Rt[9], nt[3];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            Rt[r * 3 + c] = R[c * 3 + r];
    for (int r = 0; r < 3; r++) {
        double s = 0.0;
        for (int c = 0; c < 3; c++) s += Rt[r * 3 + c] * t[c];
        nt[r] = -s;
    }
    return pose_from_Rt(Rt, nt);
}

/* Cyclic Jacobi eigenvalue algorithm for a symmetric 3x3 matrix A.
 * Writes eigenvectors as columns of V (row-major storage) and
 * eigenvalues into eigvals. A handful of sweeps is enough for a 3x3
 * matrix to converge to double precision. */
static inline void jacobi_eigen_symmetric_3x3(const double A_in[9], double V[9], double eigvals[3]) {
    double A[9];
    memcpy(A, A_in, sizeof(A));
    V[0] = 1; V[1] = 0; V[2] = 0;
    V[3] = 0; V[4] = 1; V[5] = 0;
    V[6] = 0; V[7] = 0; V[8] = 1;

    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 15; sweep++) {
        for (int pi = 0; pi < 3; pi++) {
            int p = pairs[pi][0], q = pairs[pi][1];
            double apq = A[p * 3 + q];
            if (fabs(apq) < 1e-300) continue;

            double app = A[p * 3 + p], aqq = A[q * 3 + q];
            double theta = (aqq - app) / (2.0 * apq);
            double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
            double c = 1.0 / sqrt(t * t + 1.0);
            double s = t * c;

            for (int k = 0; k < 3; k++) {
                double akp = A[k * 3 + p], akq = A[k * 3 + q];
                A[k * 3 + p] = c * akp - s * akq;
                A[k * 3 + q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; k++) {
                double apk = A[p * 3 + k], aqk = A[q * 3 + k];
                A[p * 3 + k] = c * apk - s * aqk;
                A[q * 3 + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; k++) {
                double vkp = V[k * 3 + p], vkq = V[k * 3 + q];
                V[k * 3 + p] = c * vkp - s * vkq;
                V[k * 3 + q] = s * vkp + c * vkq;
            }
        }
    }
    for (int i = 0; i < 3; i++) eigvals[i] = A[i * 3 + i];
}

static inline void mat3_transpose(const double A[9], double At[9]) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            At[r * 3 + c] = A[c * 3 + r];
}

static inline void mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) s += A[r * 3 + k] * B[k * 3 + c];
            C[r * 3 + c] = s;
        }
}

static inline double mat3_det(const double A[9]) {
    return A[0] * (A[4] * A[8] - A[5] * A[7])
         - A[1] * (A[3] * A[8] - A[5] * A[6])
         + A[2] * (A[3] * A[7] - A[4] * A[6]);
}

/* Kabsch: given H = sum_i (p_i - centroid_p)(q_i - centroid_q)^T (a 3x3
 * correlation matrix, row-major, p and q as column vectors), returns the
 * rotation R minimising sum ||R p_i - q_i||^2, via SVD of H obtained from
 * the eigendecomposition of H^T H (H = U S V^T, so H^T H = V S^2 V^T). */
static inline void kabsch_rotation(const double H[9], double R_out[9]) {
    double Ht[9], HtH[9];
    mat3_transpose(H, Ht);
    mat3_mul(Ht, H, HtH);

    double V[9], eigvals[3];
    jacobi_eigen_symmetric_3x3(HtH, V, eigvals);

    /* Columns of V are eigenvectors of H^T H; singular values are their
     * sqrt. Recover U's columns as H*v_i / sigma_i. */
    double sigma[3];
    for (int i = 0; i < 3; i++) sigma[i] = sqrt(eigvals[i] > 0.0 ? eigvals[i] : 0.0);

    double U[9];
    for (int col = 0; col < 3; col++) {
        double v[3] = {V[0 * 3 + col], V[1 * 3 + col], V[2 * 3 + col]};
        double Hv[3];
        for (int r = 0; r < 3; r++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) s += H[r * 3 + k] * v[k];
            Hv[r] = s;
        }
        double denom = (sigma[col] > 1e-12) ? sigma[col] : 1.0;
        for (int r = 0; r < 3; r++) U[r * 3 + col] = Hv[r] / denom;
    }

    /* R = V * diag(1,1,d) * U^T, d = sign(det(V U^T)), so R is always a
     * proper rotation (det +1), never a reflection. */
    double Ut[9], VUt[9];
    mat3_transpose(U, Ut);
    mat3_mul(V, Ut, VUt);
    double d = (mat3_det(VUt) < 0.0) ? -1.0 : 1.0;

    double Vd[9];
    for (int r = 0; r < 3; r++) {
        Vd[r * 3 + 0] = V[r * 3 + 0];
        Vd[r * 3 + 1] = V[r * 3 + 1];
        Vd[r * 3 + 2] = V[r * 3 + 2] * d;
    }
    mat3_mul(Vd, Ut, R_out);
}

/* Rodrigues' formula: axis-angle vector -> 3x3 rotation matrix. Used to
 * turn a small-motion 6-DoF update [rotvec | translation] (from the
 * point-to-plane normal-equation solve) into a rigid delta transform. */
static inline void rotvec_to_matrix(const double w[3], double R[9]) {
    double theta = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (theta < 1e-12) {
        R[0] = 1; R[1] = 0; R[2] = 0;
        R[3] = 0; R[4] = 1; R[5] = 0;
        R[6] = 0; R[7] = 0; R[8] = 1;
        return;
    }
    double k[3] = {w[0] / theta, w[1] / theta, w[2] / theta};
    double K[9] = {
        0, -k[2], k[1],
        k[2], 0, -k[0],
        -k[1], k[0], 0,
    };
    double K2[9];
    mat3_mul(K, K, K2);
    double s = sin(theta), c = 1.0 - cos(theta);
    for (int i = 0; i < 9; i++) {
        double eye = (i == 0 || i == 4 || i == 8) ? 1.0 : 0.0;
        R[i] = eye + s * K[i] + c * K2[i];
    }
}

/* Cholesky solve of a 6x6 SPD system Ax=b (A row-major). Returns 0 on
 * success, nonzero if A isn't positive definite (degenerate geometry --
 * too few/co-planar correspondences for a unique 6-DoF solution). */
static inline int cholesky_solve_6x6(const double A[36], const double b[6], double x[6]) {
    double L[36];
    memset(L, 0, sizeof(L));
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * 6 + j];
            for (int k = 0; k < j; k++) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (s <= 1e-15) return 1;
                L[i * 6 + j] = sqrt(s);
            } else {
                L[i * 6 + j] = s / L[j * 6 + j];
            }
        }
    }
    double y[6];
    for (int i = 0; i < 6; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * 6 + k] * y[k];
        y[i] = s / L[i * 6 + i];
    }
    for (int i = 5; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 6; k++) s -= L[k * 6 + i] * x[k];
        x[i] = s / L[i * 6 + i];
    }
    return 0;
}
