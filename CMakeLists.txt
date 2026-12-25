cmake_minimum_required(VERSION 3.16)
project(densityforge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DENSITYFORGE_BUILD_TESTS "Build DensityForge tests" ON)
option(DENSITYFORGE_USE_CUDA "Build the optional CUDA partition backend" OFF)

add_library(densityforge_core
  src/geometry.cpp
  src/types.cpp
  src/cube.cpp
  src/reference.cpp
  src/reference_vjp.cpp
  src/core.cpp
  src/ddec6.cpp
  src/partition.cpp
  src/reshaping.cpp
  src/reshaping_vjp.cpp
  src/reshaping_tail_vjp.cpp
  src/conditioning_vjp.cpp
  src/weighted_average_vjp.cpp
  src/kappa_vjp.cpp
  src/stockholder_statistics_vjp.cpp
  src/ddec6_vjp.cpp
  src/stockholder.cpp
  src/differentiable.cpp
  src/stockholder_reference_vjp.cpp
  src/stockholder_geometry_response.cpp
  src/wfx.cpp
  src/vasp.cpp
)
target_include_directories(densityforge_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(densityforge_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)

if(DENSITYFORGE_USE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  target_sources(densityforge_core PRIVATE src/cuda_partition.cu)
  target_link_libraries(densityforge_core PRIVATE CUDA::cudart)
  target_compile_definitions(densityforge_core PUBLIC DENSITYFORGE_USE_CUDA)
  target_compile_options(densityforge_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()

add_executable(densityforge apps/densityforge.cpp)
target_link_libraries(densityforge PRIVATE densityforge_core)
target_compile_options(densityforge PRIVATE -Wall -Wextra -Wpedantic)

install(TARGETS densityforge densityforge_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)

if(DENSITYFORGE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
