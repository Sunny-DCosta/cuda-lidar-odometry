"""Independent correctness check for the CUDA-C point-to-point ICP kernel.

Runs Open3D's point-to-point ICP on the same KITTI frame pair, same
initial pose, same correspondence threshold, and same iteration count as
the CUDA-C pipeline, so fitness/RMSE/transform can be compared directly
against the numbers `lidar_odometry.exe` prints.

Run:  python validate_pair.py <sequence_dir> [--max-corr 1.0] [--iters 30]
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def load_bin(path):
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(raw[:, :3].astype(np.float64))
    return pcd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_dir")
    parser.add_argument("--max-corr", type=float, default=1.0)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    seq = Path(args.sequence_dir)
    frame0 = load_bin(seq / "velodyne" / "000000.bin")
    frame1 = load_bin(seq / "velodyne" / "000001.bin")
    print(f"frame 0: {len(frame0.points)} points, frame 1: {len(frame1.points)} points")

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=0.0, relative_rmse=0.0, max_iteration=args.iters
    )
    result = o3d.pipelines.registration.registration_icp(
        frame1, frame0, args.max_corr, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria,
    )

    print(f"\nOpen3D point-to-point ICP over {args.iters} iterations:")
    print(f"  fitness:     {result.fitness:.4f}")
    print(f"  inlier RMSE: {result.inlier_rmse:.6f} m")
    print("  T_rel (frame1 -> frame0):")
    print(np.array_str(result.transformation, precision=6, suppress_small=True))


if __name__ == "__main__":
    main()
