"""ATE/RPE evaluation for the CUDA-C LiDAR odometry trajectory, via `evo`
(the standard trajectory-evaluation toolkit used across SLAM/odometry
papers and the KITTI ecosystem).

Both the ground truth and our estimated trajectory are already in the
camera0 frame and KITTI pose-file format (main.cu applies the Tr
calibration when writing its output), so no extra conversion is needed
here -- just hand both files to evo.

Run:  python evaluate.py <ground_truth.txt> <estimated.txt> [--out-dir results]
"""

import argparse
import json
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

# Resolve evo's CLI tools relative to the running interpreter rather than
# relying on PATH -- this script is normally invoked with tenv's
# python.exe by full path, and that venv's Scripts/ dir isn't on PATH.
SCRIPTS_DIR = Path(sysconfig.get_path("scripts"))


def evo_tool(name):
    exe = SCRIPTS_DIR / f"{name}.exe"
    return str(exe) if exe.exists() else name


def run_evo(cmd, label):
    print(f"--- {label} ---")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"{label} failed (exit {result.returncode})")
    return result.stdout


def read_stats(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("stats.json") as f:
            return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth")
    parser.add_argument("estimated")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--align", action="store_true", default=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    stem = Path(args.estimated).stem
    ape_zip = out_dir / f"ape_{stem}.zip"
    rpe_zip = out_dir / f"rpe_{stem}.zip"
    ape_zip.unlink(missing_ok=True)
    rpe_zip.unlink(missing_ok=True)

    ape_cmd = [evo_tool("evo_ape"), "kitti", args.ground_truth, args.estimated,
               "--save_results", str(ape_zip)]
    if args.align:
        ape_cmd.append("--align")
    run_evo(ape_cmd, "ATE (absolute trajectory error, meters)")

    rpe_cmd = [evo_tool("evo_rpe"), "kitti", args.ground_truth, args.estimated,
               "--save_results", str(rpe_zip)]
    run_evo(rpe_cmd, "RPE (relative pose error, per-frame, meters)")

    ape_stats = read_stats(ape_zip)
    rpe_stats = read_stats(rpe_zip)

    print("\n=== Summary ===")
    print(f"{'metric':<10} {'rmse':>10} {'mean':>10} {'median':>10} {'std':>10}")
    for name, s in [("ATE", ape_stats), ("RPE", rpe_stats)]:
        print(f"{name:<10} {s['rmse']:>10.4f} {s['mean']:>10.4f} "
              f"{s['median']:>10.4f} {s['std']:>10.4f}")


if __name__ == "__main__":
    main()
