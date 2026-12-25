add_executable(densityforge_tests
  test_main.cpp
  test_geometry.cpp
  test_cube.cpp
  test_reference.cpp
  test_reference_vjp.cpp
  test_reshaping.cpp
  test_reshaping_vjp.cpp
  test_reshaping_tail_vjp.cpp
  test_conditioning_vjp.cpp
  test_weighted_average_vjp.cpp
  test_kappa_vjp.cpp
  test_stockholder_statistics_vjp.cpp
  test_ddec6_vjp.cpp
  test_stockholder.cpp
  test_differentiable.cpp
  test_stockholder_reference_vjp.cpp
  test_stockholder_geometry_response.cpp
  test_ddec6.cpp
  test_wfx.cpp
  test_vasp.cpp
  test_cuda_partition.cpp
)
target_include_directories(densityforge_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(densityforge_tests PRIVATE densityforge_core)
target_compile_options(densityforge_tests PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME densityforge_unit COMMAND densityforge_tests)
