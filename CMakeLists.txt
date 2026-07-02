cmake_minimum_required(VERSION 3.24)
project(lidar_odometry LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)  # RTX 4060 Laptop GPU (Ada, sm_89)

find_package(CUDAToolkit REQUIRED)

add_executable(lidar_odometry
    src/main.cu
    src/kitti_io.cpp
    src/spatial_grid.cu
    src/icp_point_to_point.cu
    src/normals.cu
    src/icp_point_to_plane.cu
    src/icp_point_to_plane_graph.cu
)

target_link_libraries(lidar_odometry PRIVATE CUDA::cudart CUDA::cusolver CUDA::cublas)
target_include_directories(lidar_odometry PRIVATE src)

# CUB/CCCL headers require MSVC's standards-conforming preprocessor.
target_compile_options(lidar_odometry PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
)

# CUB/Thrust ship header-only with the CUDA Toolkit; CUDAToolkit::toolkit
# include dirs are already picked up via the CUDA language support.
