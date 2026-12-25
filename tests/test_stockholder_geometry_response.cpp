#include "densityforge/reference.hpp"
#include "densityforge/stockholder.hpp"

#include "test_framework.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace densityforge;

struct Fixture {
  System system;
  DensityGrid grid;
  ReferenceLibrary reference;
  std::vector<Real> reference_charges;
  std::vector<Real> upstream;
  Real power = 1.0;
  Real tolerance = 1e-10;
  Real cutoff_bohr = 2.0;
  std::size_t nshells = 4;
  Real step = 1e-4;
};

ReferenceLibrary synthetic_reference(std::size_t nshells) {
  ReferenceLibrary reference;
  RadialProfile profile;
  profile.atomic_number = 1;
  profile.charge = 0;
  profile.electron_count = 1;
  profile.cutoff_bohr = 10.0;
  profile.raw_shell_density.assign(nshells, 0.1);
  profile.shell_density = profile.raw_shell_density;
  reference.profiles[{1, 0}] = std::move(profile);
  return reference;
}

Fixture fixture() {
  Fixture value;
  value.system.Z = {1};
  value.system.R = {{0.4, 0.0, 0.0}};
  value.system.total_charge = 0.0;
  value.grid.rho = {0.4, 1.1};
  value.grid.shape = {2, 1, 1};
  value.grid.grid_vectors = {{{0.5, 0.0, 0.0},
                              {0.0, 2.0, 0.0},
                              {0.0, 0.0, 2.0}}};
  value.grid.volume_element = 1.0;
  value.reference = synthetic_reference(4);
  value.reference_charges = {0.0};
  value.upstream = {1.0};
  value.cutoff_bohr = 2.0;
  value.nshells = 4;
  value.step = 1e-4;
  return value;
}

void fixed_topology_is_zero() {
  const auto input = fixture();
  const auto result = stockholder_geometry_response(
      input.system, input.grid, input.reference, input.reference_charges,
      input.power, input.tolerance, input.upstream, input.cutoff_bohr,
      input.nshells, input.step);
  test::check(result.coordinate_gradient.size() == 3,
              "coordinate gradient size");
  test::check(result.cell_gradient.empty(), "cell gradient should be empty");
  test::check(result.baseline_incidence_count > 0,
              "baseline incidence count");
  for (std::size_t component = 0; component < 3; ++component) {
    test::check_close(result.coordinate_gradient[component], 0.0, 0.0,
                      "fixed topology coordinate gradient");
    test::check(!result.coordinate_topology_changed[component],
                "fixed topology coordinate flag");
    test::check(result.coordinate_incidence_difference[component] == 0,
                "fixed topology coordinate difference");
  }
}

void coordinate_shell_crossing_is_undefined() {
  auto input = fixture();
  input.step = 0.45;
  const auto result = stockholder_geometry_response(
      input.system, input.grid, input.reference, input.reference_charges,
      input.power, input.tolerance, input.upstream, input.cutoff_bohr,
      input.nshells, input.step);
  test::check(std::isnan(result.coordinate_gradient[0]),
              "shell-crossing coordinate gradient should be NaN");
  test::check(result.coordinate_topology_changed[0],
              "shell-crossing coordinate topology flag");
  test::check(result.coordinate_incidence_difference[0] > 0,
              "shell-crossing coordinate incidence difference");
}

void periodic_cell_shell_crossing_is_undefined() {
  auto input = fixture();
  input.system.R = {{0.0, 0.0, 0.0}};
  input.system.cell = Mat3{{{1.0, 0.0, 0.0},
                            {0.0, 1.0, 0.0},
                            {0.0, 0.0, 1.0}}};
  input.system.pbc = {true, true, true};
  input.grid.rho = {0.4};
  input.grid.shape = {1, 1, 1};
  input.grid.origin = {0.92, 0.0, 0.0};
  input.grid.grid_vectors = {{{0.92, 0.0, 0.0},
                              {0.0, 1.0, 0.0},
                              {0.0, 0.0, 1.0}}};
  input.reference = synthetic_reference(2);
  input.nshells = 2;
  input.cutoff_bohr = 0.2;
  input.step = 0.05;
  const auto result = stockholder_geometry_response(
      input.system, input.grid, input.reference, input.reference_charges,
      input.power, input.tolerance, input.upstream, input.cutoff_bohr,
      input.nshells, input.step);
  test::check(result.cell_gradient.size() == 9, "cell gradient size");
  test::check(std::isnan(result.cell_gradient[0]),
              "cell shell-crossing gradient should be NaN");
  test::check(result.cell_topology_changed[0],
              "cell shell-crossing topology flag");
  test::check(result.cell_incidence_difference[0] > 0,
              "cell shell-crossing incidence difference");
}

void nonperiodic_cell_is_ignored() {
  auto input = fixture();
  input.system.cell = Mat3{{{5.0, 0.0, 0.0},
                            {0.0, 5.0, 0.0},
                            {0.0, 0.0, 5.0}}};
  input.system.pbc = {false, false, false};
  const auto result = stockholder_geometry_response(
      input.system, input.grid, input.reference, input.reference_charges,
      input.power, input.tolerance, input.upstream, input.cutoff_bohr,
      input.nshells, input.step);
  test::check(result.cell_gradient.size() == 9, "nonperiodic cell gradient size");
  for (std::size_t component = 0; component < 9; ++component) {
    test::check_close(result.cell_gradient[component], 0.0, 0.0,
                      "nonperiodic cell gradient");
    test::check(!result.cell_topology_changed[component],
                "nonperiodic cell topology flag");
  }
}

void invalid_inputs() {
  auto input = fixture();
  test::check_throws(
      [&] {
        (void)stockholder_geometry_response(
            input.system, input.grid, input.reference, input.reference_charges,
            input.power, input.tolerance, input.upstream, input.cutoff_bohr,
            input.nshells, 0.0);
      },
      "zero geometry response step");
  test::check_throws(
      [&] {
        (void)stockholder_geometry_response(
            input.system, input.grid, input.reference, {}, input.power,
            input.tolerance, input.upstream, input.cutoff_bohr, input.nshells,
            input.step);
      },
      "geometry response reference charge size");
  test::check_throws(
      [&] {
        (void)stockholder_geometry_response(
            input.system, input.grid, input.reference, input.reference_charges,
            input.power, input.tolerance, input.upstream, input.cutoff_bohr,
            input.nshells + 1, input.step);
      },
      "geometry response profile shell mismatch");
}

}  // namespace

DF_TEST(stockholder_geometry_response_fixed_topology) {
  fixed_topology_is_zero();
}
DF_TEST(stockholder_geometry_response_coordinate_shell_crossing) {
  coordinate_shell_crossing_is_undefined();
}
DF_TEST(stockholder_geometry_response_periodic_cell_shell_crossing) {
  periodic_cell_shell_crossing_is_undefined();
}
DF_TEST(stockholder_geometry_response_nonperiodic_cell) {
  nonperiodic_cell_is_ignored();
}
DF_TEST(stockholder_geometry_response_rejects_invalid_inputs) {
  invalid_inputs();
}
