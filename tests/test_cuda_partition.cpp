#ifdef DENSITYFORGE_USE_CUDA

#include "test_framework.hpp"

#include "densityforge/stockholder.hpp"

#include <cmath>
#include <limits>

using namespace densityforge;

DF_TEST(cuda_partition_matches_cpu_fp64) {
  System system;
  system.Z = {1, 2};
  system.R = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {5, 4, 3};
  grid.origin = {-2.0, -1.5, -1.0};
  grid.grid_vectors = {{{0.8, 0.0, 0.0}, {0.0, 0.8, 0.0}, {0.0, 0.0, 0.8}}};
  grid.volume_element = 0.512;
  grid.rho.resize(60);
  for (std::size_t i = 0; i < grid.rho.size(); ++i) {
    grid.rho[i] = 0.05 + static_cast<Real>(i % 7) * 0.01;
  }
  const auto geometry = build_partition_geometry(system, grid, 3.0, 12);
  const std::vector<std::vector<Real>> profiles{{0.2, 0.4, 0.8, 1.0, 0.7, 0.5,
                                                 0.3, 0.2, 0.1, 0.05, 0.02, 0.01},
                                                {0.1, 0.3, 0.6, 0.9, 0.8, 0.6,
                                                 0.4, 0.3, 0.2, 0.1, 0.05, 0.02}};
  const auto cpu = partition_profiles(system, grid, geometry, profiles, 4.0,
                                       1e-10, true, true);
  const auto gpu = partition_profiles_cuda(system, grid, geometry, profiles, 4.0,
                                           1e-10, true);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(gpu.populations[atom], cpu.populations[atom], 1e-10,
                      "CUDA population mismatch");
    for (std::size_t shell = 0; shell < profiles[atom].size(); ++shell) {
      test::check_close(gpu.shells[atom].sum_density[shell],
                        cpu.shells[atom].sum_density[shell], 1e-10,
                        "CUDA shell density mismatch");
      test::check_close(gpu.shells[atom].sum_weighted_density[shell],
                        cpu.shells[atom].sum_weighted_density[shell], 1e-10,
                        "CUDA weighted shell density mismatch");
      test::check_close(gpu.shells[atom].sum_weighted_points[shell],
                        cpu.shells[atom].sum_weighted_points[shell], 1e-10,
                        "CUDA weighted points mismatch");
      test::check(gpu.shells[atom].sum_points[shell] == cpu.shells[atom].sum_points[shell],
                  "CUDA shell point count mismatch");
    }
  }

  auto workspace = create_cuda_partition_workspace(system, grid, geometry,
                                                   profiles.front().size());
  const auto lightweight = partition_profiles_cuda(system, grid, geometry, profiles, 4.0,
                                                   1e-10, true, false, workspace);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(lightweight.populations[atom], gpu.populations[atom], 1e-10,
                      "lightweight CUDA population mismatch");
  }
  test::check_close(lightweight.diagnostics.at("uncovered_density_integral"),
                    gpu.diagnostics.at("uncovered_density_integral"), 1e-10,
                    "lightweight CUDA uncovered integral mismatch");
}

DF_TEST(cuda_vjp_matches_cpu_fp64) {
  System system;
  system.Z = {1, 2};
  system.R = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {5, 4, 3};
  grid.origin = {-2.0, -1.5, -1.0};
  grid.grid_vectors = {{{0.8, 0.0, 0.0}, {0.0, 0.8, 0.0}, {0.0, 0.0, 0.8}}};
  grid.volume_element = 0.512;
  grid.rho.resize(60);
  for (std::size_t i = 0; i < grid.rho.size(); ++i) {
    grid.rho[i] = 0.05 + static_cast<Real>(i % 7) * 0.01;
  }
  const auto geometry = build_partition_geometry(system, grid, 3.0, 12);
  const std::vector<std::vector<Real>> profiles{
      {0.2, 0.4, 0.8, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01},
      {0.1, 0.3, 0.6, 0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02}};
  const std::vector<Real> upstream{0.3, -0.7};
  const auto cpu = partition_profiles_vjp(
      system, grid, geometry, profiles, 4.0, 1e-10, upstream);
  auto workspace = create_cuda_partition_workspace(
      system, grid, geometry, profiles.front().size());
  const auto gpu = partition_profiles_vjp_cuda(
      system, grid, geometry, profiles, 4.0, 1e-10, upstream, workspace);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(gpu.populations[atom], cpu.populations[atom], 1e-10,
                      "CUDA VJP population mismatch");
    for (std::size_t shell = 0; shell < profiles[atom].size(); ++shell) {
      test::check_close(gpu.profile_gradient[atom][shell],
                        cpu.profile_gradient[atom][shell], 1e-10,
                        "CUDA VJP profile gradient mismatch");
    }
  }
  for (std::size_t index = 0; index < grid.rho.size(); ++index) {
    test::check_close(gpu.density_gradient[index],
                      cpu.density_gradient[index], 1e-10,
                      "CUDA VJP density gradient mismatch");
  }
  test::check_close(gpu.localized_power_gradient,
                    cpu.localized_power_gradient, 1e-10,
                    "CUDA VJP power gradient mismatch");
  test::check(gpu.active_grid_points == cpu.active_grid_points,
              "CUDA VJP active grid count mismatch");
  test::check(gpu.active_incidences == cpu.active_incidences,
              "CUDA VJP active incidence count mismatch");

  const std::vector<Real> second_upstream{-0.2, 0.9};
  const auto second_cpu = partition_profiles_vjp(
      system, grid, geometry, profiles, 4.0, 1e-10, second_upstream);
  const auto second_gpu = partition_profiles_vjp_cuda(
      system, grid, geometry, profiles, 4.0, 1e-10, second_upstream,
      workspace);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(second_gpu.populations[atom],
                      second_cpu.populations[atom], 1e-10,
                      "reused CUDA VJP population mismatch");
    for (std::size_t shell = 0; shell < profiles[atom].size(); ++shell) {
      test::check_close(second_gpu.profile_gradient[atom][shell],
                        second_cpu.profile_gradient[atom][shell], 1e-10,
                        "reused CUDA VJP profile gradient mismatch");
    }
  }
  for (std::size_t index = 0; index < grid.rho.size(); ++index) {
    test::check_close(second_gpu.density_gradient[index],
                      second_cpu.density_gradient[index], 1e-10,
                      "reused CUDA VJP density gradient mismatch");
  }
  test::check_close(second_gpu.localized_power_gradient,
                    second_cpu.localized_power_gradient, 1e-10,
                    "reused CUDA VJP power gradient mismatch");
}

DF_TEST(cuda_vjp_power_one_zero_and_uncovered) {
  System system;
  system.Z = {1, 2};
  system.R = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {3, 1, 1};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  grid.rho = {0.4, 1.1, 0.7};
  PartitionGeometry geometry;
  geometry.incidences = {{{0, 0}, {1, 0}, {1, 0}}, {{1, 1}, {2, 1}}};
  const std::vector<std::vector<Real>> profiles{{0.0, 0.5}, {0.2, 0.8}};
  const std::vector<Real> upstream{0.3, -0.8};
  const auto cpu = partition_profiles_vjp(
      system, grid, geometry, profiles, 1.0, 1e-10, upstream);
  const auto gpu = partition_profiles_vjp_cuda(
      system, grid, geometry, profiles, 1.0, 1e-10, upstream);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(gpu.populations[atom], cpu.populations[atom], 1e-10,
                      "CUDA VJP power-one population mismatch");
    for (std::size_t shell = 0; shell < profiles[atom].size(); ++shell) {
      test::check_close(gpu.profile_gradient[atom][shell],
                        cpu.profile_gradient[atom][shell], 1e-10,
                        "CUDA VJP power-one profile gradient mismatch");
    }
  }
  for (std::size_t index = 0; index < grid.rho.size(); ++index) {
    test::check_close(gpu.density_gradient[index],
                      cpu.density_gradient[index], 1e-10,
                      "CUDA VJP power-one density gradient mismatch");
  }
  test::check_close(gpu.localized_power_gradient,
                    cpu.localized_power_gradient, 1e-10,
                    "CUDA VJP power-one power gradient mismatch");
  test::check_close(gpu.density_gradient[0], 0.0, 0.0,
                    "CUDA VJP uncovered density gradient");
}

DF_TEST(cuda_vjp_rejects_invalid_inputs) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {1, 1, 1};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  grid.rho = {1.0};
  PartitionGeometry geometry;
  geometry.incidences = {{{0, 0}}};
  const std::vector<std::vector<Real>> profiles{{1.0}};
  test::check_throws(
      [&] {
        (void)partition_profiles_vjp_cuda(
            system, grid, geometry, profiles, 1.0, 1e-10, {1.0}, nullptr);
      },
      "null CUDA VJP workspace");
  test::check_throws(
      [&] {
        (void)partition_profiles_vjp_cuda(
            system, grid, geometry, {{0.0}}, 0.5, 1e-10, {1.0});
      },
      "singular zero-profile CUDA VJP power");
  test::check_throws(
      [&] {
        (void)partition_profiles_vjp_cuda(
            system, grid, geometry, profiles, 1.0, 1e-10,
            {std::numeric_limits<Real>::infinity()});
      },
      "nonfinite CUDA VJP upstream");
}

DF_TEST(cuda_vjp_empty_geometry) {
  System system;
  system.Z = {1, 2};
  system.R = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {2, 1, 1};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  grid.rho = {0.4, 0.7};
  PartitionGeometry geometry;
  geometry.incidences = {{}, {}};
  const std::vector<std::vector<Real>> profiles{{0.2, 0.4}, {0.3, 0.6}};
  const std::vector<Real> upstream{0.3, -0.8};
  const auto cpu = partition_profiles_vjp(
      system, grid, geometry, profiles, 1.7, 1e-10, upstream);
  const auto gpu = partition_profiles_vjp_cuda(
      system, grid, geometry, profiles, 1.7, 1e-10, upstream);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(gpu.populations[atom], 0.0, 0.0,
                      "empty-geometry CUDA VJP population");
    for (Real gradient : gpu.profile_gradient[atom]) {
      test::check_close(gradient, 0.0, 0.0,
                        "empty-geometry CUDA VJP profile gradient");
    }
  }
  for (Real gradient : gpu.density_gradient) {
    test::check_close(gradient, 0.0, 0.0,
                      "empty-geometry CUDA VJP density gradient");
  }
  test::check_close(gpu.localized_power_gradient, 0.0, 0.0,
                    "empty-geometry CUDA VJP power gradient");
  test::check(gpu.active_grid_points == cpu.active_grid_points &&
                  gpu.active_incidences == cpu.active_incidences,
              "empty-geometry CUDA VJP active counts");
}

DF_TEST(cuda_vjp_deterministic_cases) {
  const Real powers[] = {1.0, 1.7, 4.0};
  for (int test_case = 0; test_case < 12; ++test_case) {
    System system;
    system.Z = {1, 2};
    system.R = {{-0.4, 0.0, 0.0}, {0.6, 0.1, 0.0}};
    DensityGrid grid;
    grid.shape = {4, 1, 1};
    grid.origin = {-0.8, 0.0, 0.0};
    grid.grid_vectors = {{{0.5, 0.0, 0.0},
                          {0.0, 1.0, 0.0},
                          {0.0, 0.0, 1.0}}};
    grid.volume_element = 0.5;
    grid.rho = {0.2 + 0.03 * test_case, 0.5, -0.1, 0.8};
    auto geometry = build_partition_geometry(system, grid, 1.8, 3);
    if (test_case % 4 == 0 && !geometry.incidences[0].empty()) {
      const auto duplicate = geometry.incidences[0].front();
      geometry.incidences[0].push_back(duplicate);
    }
    std::vector<std::vector<Real>> profiles{
        {0.2 + 0.01 * test_case, 0.5, 0.9},
        {0.3, 0.0, 0.7 + 0.02 * test_case}};
    const std::vector<Real> upstream{0.2 - 0.03 * test_case, -0.7};
    const Real power = powers[test_case % 3];
    const auto cpu = partition_profiles_vjp(
        system, grid, geometry, profiles, power, 1e-10, upstream);
    const auto gpu = partition_profiles_vjp_cuda(
        system, grid, geometry, profiles, power, 1e-10, upstream);
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      test::check_close(gpu.populations[atom], cpu.populations[atom], 1e-10,
                        "deterministic CUDA VJP population");
      for (std::size_t shell = 0; shell < profiles[atom].size(); ++shell) {
        test::check_close(gpu.profile_gradient[atom][shell],
                          cpu.profile_gradient[atom][shell], 1e-10,
                          "deterministic CUDA VJP profile gradient");
      }
    }
    for (std::size_t index = 0; index < grid.rho.size(); ++index) {
      test::check_close(gpu.density_gradient[index],
                        cpu.density_gradient[index], 1e-10,
                        "deterministic CUDA VJP density gradient");
    }
    test::check_close(gpu.localized_power_gradient,
                      cpu.localized_power_gradient, 1e-10,
                      "deterministic CUDA VJP power gradient");
    test::check(gpu.active_grid_points == cpu.active_grid_points &&
                    gpu.active_incidences == cpu.active_incidences,
                "deterministic CUDA VJP active counts");
  }
}

#endif
