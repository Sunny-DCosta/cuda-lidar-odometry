@echo off
REM Nsight Compute needs administrator privileges on Windows (a driver-level
REM restriction on GPU perf counters) -- run this .bat from an elevated prompt.
cd /d "%~dp0"
"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.0\target\windows-desktop-win7-x64\ncu.exe" ^
  --set full --kernel-name icp_point_to_plane_kernel --launch-count 1 ^
  -o results\ncu_opt1_shared_reduction -f ^
  -- .\build\lidar_odometry.exe --point-to-plane --pair-test data\kitti\dataset\sequences\04 ^
  > results\ncu_opt1_log.txt 2>&1
echo DONE >> results\ncu_opt1_log.txt
