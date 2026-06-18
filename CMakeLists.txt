cmake_minimum_required(VERSION 3.25.2)

# RTX 4090 = sm_89. Si el servidor usa otra GPU, cambiar este valor
# o configurar con: cmake -DCMAKE_CUDA_ARCHITECTURES=XX ..
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures")

project(actividad_mochila_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(test_01
    src/main.cu
    src/genetic_algorithm_cuda.cu
    src/fitness_cuda.cu
    src/genetic_algorithm_cpu.cpp
    src/instance_loader.cpp
)

target_include_directories(test_01 PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(test_01 PRIVATE CUDA::cudart)

set_property(TARGET test_01 PROPERTY CUDA_SEPARABLE_COMPILATION ON)

target_compile_options(test_01 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
