"""Diagnostic: chain Open3D's own point-to-point ICP over N frames the
same way main.cu does (frame-to-frame, identity init, same max_corr and
iteration count), apply the same Tr conversion, and write a KITTI-format
trajectory. If this ALSO produces huge RPE, the problem is inherent to
point-to-point ICP on this data (expected -- Phase 3 fixes it with
point-to-plane). If Open3D's chain is dramatically better, the bug is in
the CUDA-C chaining/Tr logic, not the ICP math (already validated
pairwise against Open3D and known to match exactly).

Run:  python diagnose_chain.py <sequence_dir> <calib.txt> <out.txt> [n_frames]
"""

import sys
from pathlib import Path

import numpy as np
import open3d as o3d


def load_bin(path):
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(raw[:, :3].astype(np.float64))
    return pcd


def load_tr(calib_path):
    with open(calib_path) as f:
        for line in f:
            if line.startswith("Tr:"):
                vals = [float(x) for x in line[3:].split()]
                Tr = np.eye(4)
                Tr[:3, :4] = np.array(vals).reshape(3, 4)
                return Tr
    raise RuntimeError("Tr not found")


def main():
    seq_dir = Path(sys.argv[1])
    calib_path = sys.argv[2]
    out_path = sys.argv[3]
    n_frames = int(sys.argv[4]) if len(sys.argv) > 4 else 271

    Tr = load_tr(calib_path)
    Tr_inv = np.linalg.inv(Tr)

    max_corr = 1.0
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=0.0, relative_rmse=0.0, max_iteration=30
    )

    global_velo = [np.eye(4)]
    cur = load_bin(seq_dir / "velodyne" / "000000.bin")

    for i in range(n_frames - 1):
        nxt = load_bin(seq_dir / "velodyne" / f"{i+1:06d}.bin")
        result = o3d.pipelines.registration.registration_icp(
            nxt, cur, max_corr, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria,
        )
        T_rel = result.transformation
        global_velo.append(global_velo[-1] @ T_rel)
        if (i + 1) % 25 == 0:
            print(f"  pair {i+1}/{n_frames-1}: fitness {result.fitness:.4f} "
                  f"rmse {result.inlier_rmse:.4f}")
        cur = nxt

    with open(out_path, "w") as f:
        for T_velo in global_velo:
            T_cam = Tr @ T_velo @ Tr_inv
            row = T_cam[:3, :4].flatten()
            f.write(" ".join(f"{v:.9e}" for v in row) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
