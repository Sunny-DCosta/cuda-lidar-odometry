# cuda-lidar-odometry

A hand-written CUDA-C point-to-plane ICP pipeline for LiDAR odometry,
built and optimized on real KITTI Odometry driving data (sequence 04:
271 frames, ~124k points/scan). No CUDA C++ abstractions
(classes/templates) in the kernels themselves -- plain functions and
structs, compiled through `nvcc` + MSVC. Evaluated with ATE/RPE against
ground truth via `evo`, and optimized with a profile-first methodology
using Nsight Compute -- including one fix that looked textbook-correct
and didn't help, reported honestly rather than dropped.

The project is staged in three implementations, each validated against
Open3D before being trusted: naive point-to-point ICP, a point-to-plane
upgrade that fixes a real accuracy failure (not a bug) discovered along
the way, and a fully on-device, CUDA-Graph-captured version optimized
using Nsight Compute's own profiling data rather than guesswork.

## Environment

Everything runs through `tenv` (Python side) and the system CUDA
Toolkit 13.3 + MSVC Build Tools 2022 (C++ side, already installed).

```powershell
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin"
cmd /c "set PATH=$cudaBin;%PATH% && `"$vcvars`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=`"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3`" && cmake --build build"
```

At runtime, the CUDA/cuSOLVER/cuBLAS DLLs live in `CUDA\v13.3\bin\x64`
(not `bin\` directly) -- put that on PATH before running the exe.

## Getting the data

KITTI's official site only offers `data_odometry_velodyne.zip` as one
combined ~85GB archive covering all 22 sequences -- there's no
per-sequence download. `scripts/fetch_kitti_partial.py` avoids that: it
opens the remote zip's central directory over HTTP range requests (the
S3-hosted file supports them) and extracts only the entries under a
given prefix, so pulling just sequence 04 (271 frames, ~545MB) never
touches the other ~84GB.

```powershell
python scripts\fetch_kitti_partial.py `
    https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip `
    dataset/sequences/04/ data\kitti

# small files, download whole and extract normally:
#   data_odometry_poses.zip  -> data\kitti\dataset\poses\04.txt (ground truth)
#   data_odometry_calib.zip  -> data\kitti\dataset\sequences\04\calib.txt (Tr, velodyne->camera0)
```

Both are at https://s3.eu-central-1.amazonaws.com/avg-kitti/ . After
this, `data/kitti/dataset/` should contain `sequences/04/velodyne/*.bin`,
`sequences/04/calib.txt`, and `poses/04.txt`.

## Layout

```
lidar_odometry/
├── CMakeLists.txt
├── scripts/
│   └── fetch_kitti_partial.py     -- partial-zip KITTI downloader (see above)
├── src/
│   ├── types.h                    -- Point3f, Pose, Mat3f
│   ├── kitti_io.h/.cpp            -- .bin loader, calib.txt Tr parser, trajectory writer
│   ├── util.h                     -- host bbox helper
│   ├── linalg.h                   -- pose ops, Jacobi eigensolver, Kabsch, 6x6 Cholesky, Rodrigues
│   ├── spatial_grid.h/.cu         -- uniform grid, CUB radix sort + histogram + scan
│   ├── normals.h/.cu              -- range-image surface normal estimation
│   ├── icp_point_to_point.h/.cu   -- Stage A: NN + 3x3 Kabsch/SVD (host loop)
│   ├── icp_point_to_plane.h/.cu   -- Stage B: NN + 6x6 normal equations (host loop)
│   ├── icp_point_to_plane_graph.h/.cu -- Stage B, fully on-device: cuSOLVER solve + CUDA Graph
│   └── main.cu                    -- CLI, frame-pair test mode, full-sequence chaining
├── eval/
│   ├── validate_pair.py           -- Open3D cross-check for point-to-point (exact match)
│   ├── diagnose_chain.py          -- Open3D full-chain cross-check (used to rule out a chaining bug)
│   ├── evaluate.py                -- ATE/RPE via evo, against KITTI ground truth
│   └── plot_trajectory.py         -- estimated vs ground-truth trajectory plot
└── results/                       -- trajectories, ncu reports, plots
```

## Usage

```powershell
# Frame-pair correctness check (prints fitness/RMSE/transform)
.\build\lidar_odometry.exe --point-to-plane-graph --pair-test data\kitti\dataset\sequences\04

# Full-sequence odometry: chains all 270 consecutive pairs, writes a
# KITTI-format trajectory (camera-frame, via the Tr calibration)
.\build\lidar_odometry.exe --point-to-plane-graph `
    data\kitti\dataset\sequences\04 `
    data\kitti\dataset\sequences\04\calib.txt `
    results\traj_04.txt 271

# ATE/RPE against ground truth
python eval\evaluate.py data\kitti\dataset\poses\04.txt results\traj_04.txt --out-dir results

# Trajectory plot
python eval\plot_trajectory.py data\kitti\dataset\poses\04.txt results\traj_04.txt results\trajectory_comparison.png
```

Modes: `--point-to-point` (Stage A), `--point-to-plane` (Stage B, host
loop), `--point-to-plane-graph` (Stage B, fully on-device + CUDA Graph --
the final, optimized version). Default is `--point-to-plane`.

## Correctness

Every stage was cross-validated against Open3D on the same raw `.bin`
data before being trusted:

- **Point-to-point**: matches Open3D's point-to-point ICP *exactly* --
  fitness, inlier RMSE, and the full 4x4 transform agree to 6 decimal
  places, both on a single frame pair and (fitness/RMSE at every
  checkpoint) across the full 270-pair chain.
- **Point-to-plane**: matches Open3D's point-to-plane ICP closely (not
  exactly -- normals come from a different estimator: range-image
  cross-product here vs Open3D's KD-tree-based method). On frame 0->1,
  forward translation: ground truth 1.3106m, Open3D 1.3127m, ours 1.363m.

## Why point-to-plane (a real finding, not an assumption)

Point-to-point ICP chained over the full sequence produced huge drift
(ATE RMSE 94m, RPE mean 1.14m -- on the order of the per-frame motion
itself). Before assuming a bug, this was checked against an independent
Open3D chain built the same way: it reproduced the *same* ATE/RPE
magnitude (80.877 vs 80.877, matching to 4+ decimals). This confirmed
the CUDA-C implementation was correct and the error was a real,
well-documented failure mode: raw automotive LiDAR scans are dominated
by the flat road surface, and point-to-point ICP has no way to penalize
a match "sliding" along that plane -- nearby road points look equally
good regardless of the true lateral/forward offset. Point-to-plane fixes
this because its residual is zero for motion *along* a surface and only
penalizes motion *through* it, so the dominant ground-plane geometry
stops being a source of spurious agreement.

## Results (KITTI sequence 04, 271 frames)

| Stage | ATE RMSE (m) | RPE mean (m) | RPE median (m) |
|---|---|---|---|
| Point-to-point | 94.11 | 1.141 | 1.237 |
| Point-to-plane | 32.79 | 0.349 | 0.161 |

Point-to-plane cuts RPE median (typical per-frame error) by **7.7x**.
Remaining drift is expected for frame-to-frame-only odometry with no
local map or loop closure (see `results/trajectory_comparison.png`: the
estimate tracks ground truth closely at first and drifts steadily over
distance -- textbook accumulated frame-to-frame error, not a fault at
any single frame).

## Optimization (Nsight Compute, profile-first)

Every step was measured before being trusted, on the frame-0/1 pair's
point-to-plane kernel (`results/ncu_*.ncu-rep`):

| Version | Kernel duration | Compute thpt | Eligible warps | Full-sequence mean |
|---|---|---|---|---|
| Baseline | 1.70 ms | 44.3% | 26.7% | 58.5 ms/pair |
| + shared-memory reduction | 1.73 ms | 44.3% | 34.9% | 60.5 ms/pair |
| + warp-shuffle reduction | **1.04 ms** | **80.0%** | **49.3%** | **50.8 ms/pair** |
| + on-device solve + CUDA Graph | (same kernel) | -- | -- | 51.7 ms/pair |

The baseline profile's top stall reason (53.8% of stall cycles) was
threads waiting on the global-memory atomic queue: every one of up to
~124k threads that finds a correspondence issues 42 `atomicAdd`s
straight into the same 44-double accumulator. The obvious first fix --
relocate those atomics from global to `__shared__` memory, one flush per
block -- **did not help** (1.70ms -> 1.73ms). The baseline's L2 hit rate
was already 96.9%, so the atomics were resolving from cache, not
round-tripping to DRAM; moving *where* an atomic lands doesn't help when
the real cost is *how many* atomic instructions a warp issues serially.
The actual fix was a warp-shuffle reduction: `__shfl_down_sync` combines
all 32 threads in a warp into one value in registers -- no memory
traffic at all -- so only one thread per warp (not per thread) ever
touches the accumulator, a 32x cut in atomic instruction count. That
dropped kernel duration 39% (1.70ms -> 1.04ms) and is the real win here.

Moving the 6x6 solve on-device (cuSOLVER dense Cholesky) and capturing
the whole 30-iteration loop as a CUDA Graph is architecturally cleaner
(zero host synchronization inside the loop, vs ~30 small
`cudaMemcpy`+host-solve round-trips before) but produced no further
wall-clock win, honestly reported as such rather than kept on the
strength of the idea alone. This makes sense in hindsight: CUDA Graphs
pay off most when many *small* kernels are launch-overhead-bound; here,
after the warp-shuffle fix, the kernel itself is a substantial ~1ms of
real compute per launch, so the ~30 host round-trips it replaced were
already a small fraction of total time.

### Second optimization pass (combined kernel)

A later pass stacked further profile-gated stages onto the warp-shuffle
kernel, each kept or dropped on measured full-sequence timing (270
pairs) plus a fitness/RMSE/ATE parity gate:

| Stage | Change | Full-sequence mean | Verdict |
|---|---|---|---|
| (start) | warp-shuffle kernel, re-measured fresh | 51.3 ms/pair | baseline |
| 1 | `const __restrict__`; `cell_start[c+1]` replaces the `cell_count` array; symmetric `A^T A` -- accumulate only the 21 lower-triangle entries (29 reduced values, not 44) | 50.8 ms/pair | kept |
| 2 | FP32 products + warp sums, FP64 only at the global atomic (consumer Ada runs FP64 at 1/64 the FP32 rate) | 50.0 ms/pair | kept (smaller than theorized) |
| 3 | **Sort the source cloud by grid cell too** -- warps process spatially-adjacent query points: same target cells (cache reuse), similar trip counts (less divergence) | 42.5 ms/pair | kept -- **the big one** |
| 4 | Morton cell indexing | -- | skipped: a dense Morton table over this grid needs ~536MB; stage 3 already captured the locality win |
| 5 | Block-size sweep: 128 / 256 / 512 | 42.0 / 42.5 / 44.2 | 128 kept |
| 6 | Process-lifetime scratch buffers (`src/scratch.h`) -- removes ~13 `cudaMalloc`/`cudaFree` pairs per registration | **38.9 ms/pair (25.7 Hz)** | kept |

Final kernel (ncu, `results/ncu_opt3_combined.ncu-rep`): **744 us** vs
1.70ms original / 1.04ms after pass one; compute throughput 88.6%,
active threads per warp 28.8/32 (up from 24.3 -- stage 3 is exactly the
divergence fix the earlier profiles predicted, and it was worth far
more than Nsight's own ~12% estimate). Accuracy is unchanged across the
whole pass: ATE RMSE 32.23 / RPE median 0.131 vs 32.79 / 0.161 before
(differences within run-to-run variance, direction favourable).

End-to-end: **51.3 -> 38.9 ms/pair (-24%)**, kernel alone
**1.70ms -> 0.74ms (-56%)** across both passes.

**Remaining levers, not yet taken**: stream double-buffering (overlap
next frame's load/upload/normals/grid with the current pair's
iterations), shared-memory tiling of target cells (viable now that
stage 3 gives blocks coherent neighborhoods), and device-side
convergence exit via CUDA 12.4+ conditional graph nodes for a
real-time (non-benchmark) mode.

## Reproducing

```powershell
.\build\lidar_odometry.exe --point-to-plane-graph data\kitti\dataset\sequences\04 data\kitti\dataset\sequences\04\calib.txt results\traj_04.txt 271
python eval\evaluate.py data\kitti\dataset\poses\04.txt results\traj_04.txt --out-dir results
python eval\plot_trajectory.py data\kitti\dataset\poses\04.txt results\traj_04.txt results\trajectory_comparison.png
```

Nsight Compute profiling needs administrator privileges on Windows (a
driver-level restriction on GPU performance counters, separate from the
program being profiled) -- run `ncu` from an elevated prompt, or see
`run_ncu_baseline.bat` for the pattern used here.
