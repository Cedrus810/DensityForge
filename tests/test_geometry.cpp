#include "test_framework.hpp"

#include "densityforge/geometry.hpp"
#include "densityforge/stockholder.hpp"

#include <cmath>
#include <vector>

using namespace densityforge;

DF_TEST(geometry_inverse_roundtrip) {
  const Mat3 cell{{{2.0, 0.2, 0.1}, {0.0, 3.0, 0.4}, {0.1, 0.0, 4.0}}};
  const auto inverse_cell = inverse(cell);
  test::check(inverse_cell.has_value(), "cell inverse missing");
  const Vec3 original{0.3, -1.2, 2.0};
  const Vec3 fractional = row_times_matrix(original, *inverse_cell);
  const Vec3 reconstructed = row_times_matrix(fractional, cell);
  for (std::size_t i = 0; i < 3; ++i) {
    test::check_close(reconstructed[i], original[i], 1e-12, "inverse roundtrip");
  }
  test::check_close(determinant(cell), 23.978, 1e-12, "determinant");
}

DF_TEST(geometry_singular_inverse) {
  const Mat3 singular{{{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}};
  test::check(!inverse(singular).has_value(), "singular inverse should fail");
}

DF_TEST(grid_integral) {
  DensityGrid grid;
  grid.shape = {2, 2, 2};
  grid.rho = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  grid.grid_vectors = {{{0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}, {0.0, 0.0, 0.5}}};
  grid.volume_element = 0.125;
  grid.validate();
  test::check_close(grid.integrate(), 4.5, 1e-12, "grid integral");
  const Vec3 point = grid.point(1, 1, 1);
  test::check_close(point[0], 0.5, 1e-12, "grid point x");
  test::check_close(point[1], 0.5, 1e-12, "grid point y");
  test::check_close(point[2], 0.5, 1e-12, "grid point z");
}

DF_TEST(geometry_periodic_images_match_brute_force_skew_cell) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  system.pbc = {true, true, true};
  system.cell = Mat3{{{2.0, 0.0, 0.0}, {0.5, 2.0, 0.0}, {0.2, 0.3, 2.0}}};
  const Vec3 point{1.7, -0.8, 1.4};
  const Real cutoff = 2.6;
  const auto actual = periodic_image_shifts(system, point, system.R[0], cutoff);

  std::vector<Vec3> expected;
  for (int n0 = -3; n0 <= 3; ++n0) {
    for (int n1 = -3; n1 <= 3; ++n1) {
      for (int n2 = -3; n2 <= 3; ++n2) {
        const Vec3 shift = add(scale((*system.cell)[0], static_cast<Real>(n0)),
                               add(scale((*system.cell)[1], static_cast<Real>(n1)),
                                   scale((*system.cell)[2], static_cast<Real>(n2))));
        if (norm(sub(sub(point, system.R[0]), shift)) < cutoff) {
          expected.push_back(shift);
        }
      }
    }
  }

  test::check(actual.size() == expected.size(), "skew-cell image count mismatch");
  for (const Vec3& expected_shift : expected) {
    bool found = false;
    for (const Vec3& actual_shift : actual) {
      if (norm(sub(actual_shift, expected_shift)) < 1e-12) {
        found = true;
        break;
      }
    }
    test::check(found, "skew-cell brute-force image missing");
  }
}

DF_TEST(geometry_partial_pbc_keeps_nonperiodic_axis_fixed) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  system.pbc = {true, false, true};
  system.cell = Mat3{{{2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}}};

  const auto near = periodic_image_shifts(system, Vec3{1.9, 0.1, 1.9},
                                          system.R[0], 0.5);
  test::check(near.size() == 1, "partial-PBC image count mismatch");
  for (const Vec3& shift : near) {
    test::check_close(shift[1], 0.0, 0.0, "nonperiodic axis must not shift");
  }

  const auto far = periodic_image_shifts(system, Vec3{1.9, 100.0, 1.9},
                                         system.R[0], 0.5);
  test::check(far.empty(), "nonperiodic separation must not be wrapped");
}

DF_TEST(geometry_periodic_cutoff_is_strict) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  system.pbc = {true, true, true};
  system.cell = Mat3{{{2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}}};
  const auto shifts = periodic_image_shifts(system, Vec3{1.0, 0.0, 0.0},
                                            system.R[0], 1.0);
  test::check(shifts.empty(), "image exactly at cutoff must be excluded");
}

DF_TEST(geometry_origin_maps_to_first_shell_and_cutoff_is_excluded) {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {1, 1, 1};
  grid.rho = {1.0};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;

  auto geometry = build_partition_geometry(system, grid, 2.0, 4);
  test::check(geometry.incidences[0].size() == 1, "origin should have one incidence");
  test::check(geometry.incidences[0][0].shell == 0, "origin should map to first shell");

  grid.origin = {2.0, 0.0, 0.0};
  geometry = build_partition_geometry(system, grid, 2.0, 4);
  test::check(geometry.incidences[0].empty(), "cutoff endpoint should be excluded");
}
