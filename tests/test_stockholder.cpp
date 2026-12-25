#include "test_framework.hpp"

#include "densityforge/geometry.hpp"
#include "densityforge/reference.hpp"
#include "densityforge/stockholder.hpp"

#include <cmath>
#include <utility>
#include <vector>

using namespace densityforge;

namespace {

ReferenceLibrary constant_reference(int z, Real value, Real cutoff = 20.0,
                                    std::size_t shells = 20) {
  ReferenceLibrary library;
  RadialProfile profile;
  profile.atomic_number = z;
  profile.charge = 0;
  profile.electron_count = z;
  profile.cutoff_bohr = cutoff;
  profile.shell_density.assign(shells, value);
  library.profiles[{z, 0}] = std::move(profile);
  library.source_digest = "synthetic";
  return library;
}

DensityGrid constant_grid(Real value, std::array<std::size_t, 3> shape = {4, 4, 4}) {
  DensityGrid grid;
  grid.shape = shape;
  grid.rho.assign(shape[0] * shape[1] * shape[2], value);
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  return grid;
}

}  // namespace

DF_TEST(stockholder_single_atom) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  auto grid = constant_grid(0.5);
  const auto reference = constant_reference(1, 2.0);
  const auto result = stockholder_partition(system, grid, reference);
  test::check_close(result.populations[0], grid.integrate(), 1e-12,
                    "single atom population");
  test::check_close(result.charges[0], 1.0 - grid.integrate(), 1e-12,
                    "single atom charge");
  test::check_close(result.diagnostics.at("max_fraction_sum_error"), 0.0, 1e-12,
                    "fraction normalization");
  test::check_close(result.diagnostics.at("population_conservation_error"), 0.0, 1e-12,
                    "population conservation");
}

DF_TEST(stockholder_two_identical_atoms) {
  System system;
  system.Z = {1, 1};
  system.R = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  auto grid = constant_grid(0.25);
  const auto reference = constant_reference(1, 1.0);
  const auto result = stockholder_partition(system, grid, reference);
  test::check_close(result.populations[0], result.populations[1], 1e-12,
                    "identical atom populations");
  test::check_close(result.populations[0] + result.populations[1], grid.integrate(),
                    1e-12, "two atom conservation");
}

DF_TEST(stockholder_rejects_inconsistent_reference_radial_grid) {
  System system;
  system.Z = {1, 2};
  system.R = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  auto grid = constant_grid(0.1);

  ReferenceLibrary reference;
  for (const auto& [z, cutoff] : std::vector<std::pair<int, Real>>{{1, 10.0}, {2, 12.0}}) {
    RadialProfile profile;
    profile.atomic_number = z;
    profile.charge = 0;
    profile.electron_count = z;
    profile.cutoff_bohr = cutoff;
    profile.shell_density.assign(10, 0.1);
    reference.profiles[{z, 0}] = std::move(profile);
  }
  reference.source_digest = "synthetic-inconsistent-grid";

  test::check_throws([&] { (void)stockholder_partition(system, grid, reference); },
                     "inconsistent reference radial grids should fail");
}

DF_TEST(stockholder_periodic_multiple_images) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  system.pbc = {true, true, true};
  system.cell = Mat3{{{2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}}};
  auto grid = constant_grid(0.1, {2, 2, 2});
  grid.origin = {0.0, 0.0, 0.0};
  const auto reference = constant_reference(1, 1.0, 10.0, 10);
  const auto result = stockholder_partition(system, grid, reference);
  test::check_close(result.populations[0], grid.integrate(), 1e-12,
                    "periodic population conservation");
  test::check(result.diagnostics.at("evaluated_atom_images") > grid.size(),
              "periodic case should evaluate multiple images");
}

DF_TEST(stockholder_skew_cell_matches_brute_force_image_weights) {
  System system;
  system.Z = {1, 2};
  system.R = {{0.0, 0.0, 0.0}, {0.4, 0.3, 0.2}};
  system.pbc = {true, true, true};
  system.cell = Mat3{{{2.0, 0.0, 0.0}, {0.5, 2.0, 0.0}, {0.2, 0.3, 2.0}}};
  auto grid = constant_grid(0.1, {2, 2, 2});
  const Real cutoff = 2.6;
  const Real weight_h = 1.0;
  const Real weight_he = 3.0;

  ReferenceLibrary reference;
  for (const auto& [z, weight] : std::vector<std::pair<int, Real>>{{1, weight_h}, {2, weight_he}}) {
    RadialProfile profile;
    profile.atomic_number = z;
    profile.charge = 0;
    profile.electron_count = z;
    profile.cutoff_bohr = cutoff;
    profile.shell_density.assign(26, weight);
    reference.profiles[{z, 0}] = std::move(profile);
  }
  reference.source_digest = "synthetic-skew";

  std::vector<std::vector<Real>> profiles;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    profiles.push_back(reference_density_for_charge(reference, system.Z[atom], 0.0));
  }
  std::vector<Real> expected_populations(system.size(), 0.0);
  for (std::size_t i = 0; i < grid.shape[0]; ++i) {
    for (std::size_t j = 0; j < grid.shape[1]; ++j) {
      for (std::size_t k = 0; k < grid.shape[2]; ++k) {
        const Vec3 point = grid.point(i, j, k);
        std::vector<Real> point_weights(system.size(), 0.0);
        for (std::size_t atom = 0; atom < system.size(); ++atom) {
          for (int n0 = -3; n0 <= 3; ++n0) {
            for (int n1 = -3; n1 <= 3; ++n1) {
              for (int n2 = -3; n2 <= 3; ++n2) {
                const Vec3 shift = add(scale((*system.cell)[0], static_cast<Real>(n0)),
                                       add(scale((*system.cell)[1], static_cast<Real>(n1)),
                                           scale((*system.cell)[2], static_cast<Real>(n2))));
                const Real radius = norm(sub(sub(point, system.R[atom]), shift));
                if (radius < cutoff) {
                  const Real shell_width = cutoff / static_cast<Real>(profiles[atom].size());
                  const std::size_t shell = static_cast<std::size_t>(
                      std::ceil(radius / shell_width + 1e-10));
                  if (shell >= 1 && shell <= profiles[atom].size()) {
                    point_weights[atom] += profiles[atom][shell - 1];
                  }
                }
              }
            }
          }
        }
        const Real denominator = point_weights[0] + point_weights[1];
        const std::size_t index = (i * grid.shape[1] + j) * grid.shape[2] + k;
        for (std::size_t atom = 0; atom < system.size(); ++atom) {
          expected_populations[atom] +=
              grid.rho[index] * grid.volume_element * point_weights[atom] / denominator;
        }
      }
    }
  }

  const auto result = stockholder_partition(system, grid, reference);
  test::check_close(result.populations[0], expected_populations[0], 1e-12,
                    "skew-cell hydrogen population");
  test::check_close(result.populations[1], expected_populations[1], 1e-12,
                    "skew-cell helium population");
  test::check_close(result.populations[0] + result.populations[1], grid.integrate(),
                    1e-12, "skew-cell population conservation");
}

DF_TEST(stockholder_rejects_uncovered_density) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  auto grid = constant_grid(1.0, {2, 2, 2});
  grid.origin = {100.0, 100.0, 100.0};
  const auto reference = constant_reference(1, 1.0, 1.0, 10);
  test::check_throws([&] { (void)stockholder_partition(system, grid, reference); },
                     "uncovered density should fail");
}

DF_TEST(stockholder_accepts_small_negative_density_integral) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  auto grid = constant_grid(0.0, {2, 2, 2});
  grid.rho[0] = -1e-5;
  grid.rho[1] = 1.0;
  const auto reference = constant_reference(1, 1.0, 20.0, 20);
  const auto result = stockholder_partition(system, grid, reference);
  test::check_close(result.diagnostics.at("negative_density_integral"),
                    -1e-5, 1e-12, "negative density diagnostic");
}

DF_TEST(stockholder_normalizes_uncovered_density) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  auto grid = constant_grid(1.0, {2, 2, 2});
  grid.origin = {0.0, 0.0, 0.0};
  const auto reference = constant_reference(1, 1.0, 1.0, 10);
  StockholderOptions options;
  options.uncovered_policy = UncoveredDensityPolicy::NormalizeToIntegrated;
  const auto result = stockholder_partition(system, grid, reference, options);
  test::check_close(result.populations[0], grid.integrate(), 1e-12,
                    "normalized uncovered population");
  test::check_close(result.diagnostics.at("uncovered_density_integral"),
                    7.0, 1e-12, "uncovered integral diagnostic");
}

DF_TEST(stockholder_reports_low_density_uncovered_points) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  auto grid = constant_grid(0.0, {2, 2, 2});
  grid.rho[0] = 1.0;
  grid.rho[1] = 1e-6;
  const auto reference = constant_reference(1, 1.0, 0.5, 10);
  StockholderOptions options;
  options.uncovered_policy = UncoveredDensityPolicy::NormalizeToIntegrated;
  const auto result = stockholder_partition(system, grid, reference, options);

  test::check_close(result.diagnostics.at("uncovered_density_points"), 1.0, 0.0,
                    "low-density uncovered point count");
  test::check_close(result.diagnostics.at("uncovered_density_integral"), 1e-6, 1e-12,
                    "low-density uncovered integral");
  test::check_close(result.populations[0], 1.000001, 1e-12,
                    "low density must not be discarded");
}

DF_TEST(stockholder_normalizes_to_target_electrons) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  auto grid = constant_grid(0.5);
  const auto reference = constant_reference(1, 2.0);
  StockholderOptions options;
  options.target_electrons = 3.0;
  const auto result = stockholder_partition(system, grid, reference, options);
  test::check_close(result.populations[0], 3.0, 1e-12,
                    "target electron normalization");
  test::check_close(result.charges[0], -2.0, 1e-12,
                    "charge after target normalization");
}

DF_TEST(stockholder_localized_power_changes_partition) {
  System system;
  system.Z = {1, 1};
  system.R = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  auto grid = constant_grid(0.0, {3, 3, 3});
  grid.origin = {-1.0, -1.0, -1.0};
  for (std::size_t i = 0; i < grid.shape[0]; ++i) {
    for (std::size_t j = 0; j < grid.shape[1]; ++j) {
      for (std::size_t k = 0; k < grid.shape[2]; ++k) {
        const Real x = grid.point(i, j, k)[0];
        grid.rho[(i * grid.shape[1] + j) * grid.shape[2] + k] =
            std::exp(-(x + 1.0) * (x + 1.0));
      }
    }
  }
  ReferenceLibrary library;
  RadialProfile profile;
  profile.atomic_number = 1;
  profile.charge = 0;
  profile.electron_count = 1;
  profile.cutoff_bohr = 3.0;
  profile.shell_density.resize(20);
  for (std::size_t shell = 0; shell < 20; ++shell) {
    profile.shell_density[shell] = 1.0 - 0.02 * static_cast<Real>(shell);
  }
  library.profiles[{1, 0}] = std::move(profile);
  library.source_digest = "synthetic";

  StockholderOptions ordinary;
  ordinary.localized_power = 1.0;
  StockholderOptions localized;
  localized.localized_power = 4.0;
  const auto normal_result = stockholder_partition(system, grid, library, ordinary);
  const auto local_result = stockholder_partition(system, grid, library, localized);
  test::check(std::abs(normal_result.charges[0] - local_result.charges[0]) > 1e-6,
              "localized power should change partition");
}
