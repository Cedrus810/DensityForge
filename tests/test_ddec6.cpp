#include "test_framework.hpp"

#include "densityforge/ddec6.hpp"

#include <cmath>
#include <limits>

using namespace densityforge;

namespace {

ReferenceLibrary single_hydrogen_reference(int shells = 20) {
  ReferenceLibrary library;
  RadialProfile profile;
  profile.atomic_number = 1;
  profile.charge = 0;
  profile.electron_count = 1;
  profile.cutoff_bohr = 10.0;
  profile.shell_density.assign(static_cast<std::size_t>(shells), 1.0);
  library.profiles[{1, 0}] = std::move(profile);
  library.source_digest = "synthetic-ddec6";
  return library;
}

System single_hydrogen_system() {
  System system;
  system.Z = {1};
  system.R = {{0.0, 0.0, 0.0}};
  return system;
}

DensityGrid single_hydrogen_grid(Real density = 0.5) {
  DensityGrid grid;
  grid.shape = {3, 3, 3};
  grid.rho.assign(27, density);
  grid.origin = {-1.0, -1.0, -1.0};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  return grid;
}

}  // namespace

DF_TEST(ddec6_single_atom_completes_seven_stages) {
  const auto system = single_hydrogen_system();
  const auto grid = single_hydrogen_grid();

  const auto reference = single_hydrogen_reference();
  Ddec6Options options;
  options.max_iterations = 20;
  const auto result = ddec6_partition(system, grid, reference, options);

  test::check(result.stage_traces.size() == 7, "DDEC6 stage trace count");
  for (std::size_t i = 0; i < result.stage_traces.size(); ++i) {
    test::check(result.stage_traces[i].iteration == static_cast<int>(i + 1),
                "DDEC6 stage trace ordering");
  }
  test::check(result.partition.diagnostics.at("completed_steps") == 7.0,
              "DDEC6 did not complete seven stages");
  test::check(result.partition.diagnostics.at("converged") == 1.0,
              "DDEC6 convergence flag");
  test::check(result.partition.diagnostics.at("monotonic_reshape_qp") == 0.0,
              "default DDEC6 should use Chargemol-compatible reshaping");
  test::check(result.partition.provenance.at("monotonic_reshape") ==
                  "chargemol_compatible",
              "default reshaping provenance missing");
  test::check_close(result.partition.charges[0], 0.0, 1e-8,
                    "single-atom DDEC6 charge");
  test::check_close(result.partition.diagnostics.at("charge_sum"), 0.0, 1e-8,
                    "single-atom charge conservation");
  for (const auto& trace : result.stage_traces) {
    for (Real charge : trace.charges) {
      test::check(std::isfinite(charge), "non-finite DDEC6 stage charge");
    }
  }
}

DF_TEST(ddec6_qp_mode_completes_and_records_provenance) {
  const auto system = single_hydrogen_system();
  const auto grid = single_hydrogen_grid();
  const auto reference = single_hydrogen_reference();
  Ddec6Options options;
  options.max_iterations = 20;
  options.monotonic_reshape_mode = MonotonicReshapeMode::ExactQp;
  const auto result = ddec6_partition(system, grid, reference, options);

  test::check(result.partition.diagnostics.at("completed_steps") == 7.0,
              "QP reshaping did not complete seven stages");
  test::check(result.partition.diagnostics.at("converged") == 1.0,
              "QP reshaping did not converge");
  test::check(result.partition.diagnostics.at("monotonic_reshape_qp") == 1.0,
              "QP reshaping diagnostic missing");
  test::check(result.partition.provenance.at("monotonic_reshape") == "exact_qp",
              "QP reshaping provenance missing");
  test::check(!result.final_profiles.empty(), "QP reshaping final profiles missing");
  for (const auto& profile : result.final_profiles) {
    for (Real value : profile) {
      test::check(std::isfinite(value), "non-finite QP final profile");
    }
  }
}

DF_TEST(ddec6_rejects_too_few_iterations) {
  const auto system = single_hydrogen_system();
  const auto grid = single_hydrogen_grid();
  const auto reference = single_hydrogen_reference();
  Ddec6Options options;
  options.max_iterations = 6;
  test::check_throws([&] { (void)ddec6_partition(system, grid, reference, options); },
                     "DDEC6 accepted an iteration limit below seven");
}

DF_TEST(ddec6_rejects_invalid_charge_tolerance) {
  const auto system = single_hydrogen_system();
  const auto grid = single_hydrogen_grid();
  const auto reference = single_hydrogen_reference();
  for (Real tolerance : {0.0, -1.0, std::numeric_limits<Real>::quiet_NaN()}) {
    Ddec6Options options;
    options.charge_tolerance = tolerance;
    test::check_throws([&] { (void)ddec6_partition(system, grid, reference, options); },
                       "DDEC6 accepted an invalid charge tolerance");
  }
}

DF_TEST(ddec6_rejects_nonpositive_valence_count) {
  auto system = single_hydrogen_system();
  system.total_charge = 1.0;
  const auto grid = single_hydrogen_grid();
  const auto reference = single_hydrogen_reference();
  test::check_throws([&] { (void)ddec6_partition(system, grid, reference); },
                     "DDEC6 accepted a nonpositive valence-electron count");
}

DF_TEST(ddec6_rejects_zero_density) {
  const auto system = single_hydrogen_system();
  const auto grid = single_hydrogen_grid(0.0);
  const auto reference = single_hydrogen_reference();
  test::check_throws([&] { (void)ddec6_partition(system, grid, reference); },
                     "DDEC6 accepted a zero-density grid");
}

DF_TEST(ddec6_rejects_inconsistent_reference_radial_grid) {
  System system;
  system.Z = {1, 2};
  system.R = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  DensityGrid grid;
  grid.shape = {1, 1, 1};
  grid.rho = {0.5};
  grid.origin = {-9.9, 0.0, 0.0};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;

  auto reference = single_hydrogen_reference(20);
  const auto other = single_hydrogen_reference(21);
  auto second = other.profiles.at({1, 0});
  second.atomic_number = 2;
  second.electron_count = 2;
  reference.profiles[{2, 0}] = std::move(second);
  test::check_throws([&] { (void)ddec6_partition(system, grid, reference); },
                     "DDEC6 accepted inconsistent reference shell counts");
}

DF_TEST(ddec6_charged_single_atom_conserves_charge_without_radial_output) {
  auto system = single_hydrogen_system();
  system.total_charge = -1.0;
  const auto grid = single_hydrogen_grid(2.0 / 27.0);
  const auto reference = single_hydrogen_reference();
  Ddec6Options options;
  options.max_iterations = 7;
  options.compute_radial = false;
  const auto result = ddec6_partition(system, grid, reference, options);

  test::check(result.partition.radial_density.empty(), "radial output was not disabled");
  test::check_close(result.partition.charges[0], -1.0, 1e-10,
                    "charged single-atom DDEC6 charge");
  test::check_close(result.partition.populations[0], 2.0, 1e-10,
                    "charged single-atom DDEC6 population");
  test::check_close(result.partition.diagnostics.at("charge_sum"), -1.0, 1e-10,
                    "charged single-atom charge conservation");
  test::check(result.stage_traces.size() == 7, "seven-stage limit produced extra traces");
}

DF_TEST(ddec6_kappa_cycle_preserves_nonnegative_valence_population) {
  System system;
  system.Z = {1, 1};
  system.R = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  system.core_population = {0.4, 0.0};

  DensityGrid grid;
  grid.shape = {5, 3, 3};
  grid.origin = {-2.0, -1.0, -1.0};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  grid.rho.assign(45, 0.01);
  for (std::size_t j = 0; j < 3; ++j) {
    for (std::size_t k = 0; k < 3; ++k) {
      grid.rho[(1 * 3 + j) * 3 + k] = 0.0;
      grid.rho[(3 * 3 + j) * 3 + k] = 0.2;
    }
  }

  const auto reference = single_hydrogen_reference();
  Ddec6Options options;
  options.max_iterations = 100;
  const auto result = ddec6_partition(system, grid, reference, options);

  test::check(result.partition.diagnostics.at("kappa_updates") > 0.0,
              "synthetic system did not trigger kappa updates");
  test::check(result.partition.diagnostics.at("minimum_valence_population") < 0.0,
              "synthetic system did not exercise the negative-valence branch");
  test::check(result.stage_traces.size() > 7, "kappa cycles did not add stage traces");
  test::check(result.partition.diagnostics.at("completed_steps") == 7.0,
              "kappa cycles prevented seven-stage completion");
  for (Real population : result.partition.populations) {
    test::check(population >= -options.charge_tolerance,
                "kappa cycles left a negative final valence population");
  }
}

DF_TEST(ddec6_clamps_negative_density_before_partition) {
  System system;
  system.Z = {1, 1};
  system.R = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  DensityGrid grid;
  grid.shape = {5, 3, 3};
  grid.origin = {-2.0, -1.0, -1.0};
  grid.grid_vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  grid.volume_element = 1.0;
  grid.rho.assign(45, 0.02);
  grid.rho[0] = -0.005;
  grid.rho[44] = -0.01;

  auto clamped = grid;
  for (Real& value : clamped.rho) {
    value = std::max(value, 0.0);
  }

  const auto reference = single_hydrogen_reference();
  const auto actual = ddec6_partition(system, grid, reference);
  const auto expected = ddec6_partition(system, clamped, reference);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    test::check_close(actual.partition.charges[atom], expected.partition.charges[atom],
                      1e-12, "negative density was not clamped before DDEC6 partitioning");
  }
  test::check_close(actual.partition.diagnostics.at("integrated_electrons"),
                    expected.partition.diagnostics.at("integrated_electrons"), 1e-12,
                    "DDEC6 electron integral includes negative density");
}
