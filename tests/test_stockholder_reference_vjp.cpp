#include "densityforge/reference.hpp"
#include "densityforge/stockholder.hpp"

#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {

using namespace densityforge;

struct Fixture {
  System system;
  DensityGrid grid;
  PartitionGeometry geometry;
  ReferenceLibrary reference;
  std::vector<Real> reference_charges{-0.5, 0.25};
  Real power = 1.7;
  Real tolerance = 1e-10;
  std::vector<Real> upstream{0.3, -0.8};

  Fixture() {
    system.Z = {1, 1};
    system.R = {{0.0, 0.0, 0.0}, {0.8, 0.0, 0.0}};
    system.total_charge = 0.0;
    grid.rho = {0.4, 1.1, 0.7, -0.2};
    grid.shape = {4, 1, 1};
    grid.grid_vectors = {{{0.5, 0.0, 0.0},
                          {0.0, 2.0, 0.0},
                          {0.0, 0.0, 2.0}}};
    grid.volume_element = 2.0;
    geometry = build_partition_geometry(system, grid, 10.0, 10);
    for (int charge : {-1, 0, 1}) {
      RadialProfile profile;
      profile.atomic_number = 1;
      profile.charge = charge;
      profile.electron_count = 1 - charge;
      profile.cutoff_bohr = 10.0;
      profile.raw_shell_density.assign(10, 0.1 + 0.02 * (charge + 1));
      profile.shell_density = profile.raw_shell_density;
      reference.profiles[{1, charge}] = std::move(profile);
    }
  }

  std::vector<std::vector<Real>> profiles(
      const std::vector<Real>& charges) const {
    std::vector<std::vector<Real>> result;
    result.reserve(system.size());
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      result.push_back(reference_density_for_charge(
          reference, system.Z[atom], charges[atom]));
    }
    return result;
  }

  Real objective(const DensityGrid& density, const std::vector<Real>& charges,
                 Real localized_power) const {
    const auto result = partition_profiles(
        system, density, geometry, profiles(charges), localized_power,
        tolerance, false);
    Real value = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      value += upstream[atom] * result.populations[atom];
    }
    return value;
  }
};

void check_vector_close(const std::vector<Real>& actual,
                        const std::vector<Real>& expected, Real tolerance,
                        const std::string& label) {
  test::check(actual.size() == expected.size(), label + " size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    test::check_close(actual[i], expected[i], tolerance,
                      label + " index " + std::to_string(i));
  }
}

void forward_and_metadata() {
  Fixture fixture;
  const auto result = stockholder_reference_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream);
  const auto forward = partition_profiles(
      fixture.system, fixture.grid, fixture.geometry,
      fixture.profiles(fixture.reference_charges), fixture.power,
      fixture.tolerance, false);
  check_vector_close(result.populations, forward.populations, 1e-13,
                     "reference stockholder forward populations");
  check_vector_close(result.interpolation_fraction, {0.5, 0.25}, 0.0,
                     "reference stockholder interpolation fractions");
  test::check(result.lower_reference_charge == std::vector<int>({-1, 0}),
              "reference stockholder lower nodes");
  test::check(result.upper_reference_charge == std::vector<int>({0, 1}),
              "reference stockholder upper nodes");

  const auto direct = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry,
      fixture.profiles(fixture.reference_charges), fixture.power,
      fixture.tolerance, fixture.upstream);
  for (std::size_t atom = 0; atom < fixture.system.size(); ++atom) {
    check_vector_close(result.profile_gradient[atom],
                       direct.profile_gradient[atom], 1e-13,
                       "reference stockholder profile gradient");
  }
  test::check_close(result.localized_power_gradient,
                    direct.localized_power_gradient, 1e-13,
                    "reference stockholder power gradient");
}

void finite_difference_checks() {
  Fixture fixture;
  const auto result = stockholder_reference_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream);
  constexpr Real step = 1e-6;
  for (std::size_t index = 0; index < fixture.grid.rho.size(); ++index) {
    auto plus = fixture.grid;
    auto minus = fixture.grid;
    plus.rho[index] += step;
    minus.rho[index] -= step;
    const Real numerical =
        (fixture.objective(plus, fixture.reference_charges, fixture.power) -
         fixture.objective(minus, fixture.reference_charges, fixture.power)) /
        (2.0 * step);
    test::check_close(result.density_gradient[index], numerical, 2e-8,
                      "reference stockholder density finite difference");
  }
  for (std::size_t atom = 0; atom < fixture.reference_charges.size(); ++atom) {
    auto plus = fixture.reference_charges;
    auto minus = fixture.reference_charges;
    plus[atom] += step;
    minus[atom] -= step;
    const Real numerical =
        (fixture.objective(fixture.grid, plus, fixture.power) -
         fixture.objective(fixture.grid, minus, fixture.power)) /
        (2.0 * step);
    test::check_close(result.reference_charge_gradient[atom], numerical, 2e-8,
                      "reference stockholder charge finite difference");
  }
  const Real numerical_power =
      (fixture.objective(fixture.grid, fixture.reference_charges,
                         fixture.power + step) -
       fixture.objective(fixture.grid, fixture.reference_charges,
                         fixture.power - step)) /
      (2.0 * step);
  test::check_close(result.localized_power_gradient, numerical_power, 2e-8,
                    "reference stockholder power finite difference");
}

void conservation_and_validation() {
  Fixture fixture;
  fixture.upstream = {1.0, 1.0};
  const auto result = stockholder_reference_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream);
  test::check_close(std::accumulate(result.density_gradient.begin(),
                                    result.density_gradient.end(), 0.0),
                    fixture.grid.volume_element * result.active_grid_points,
                    1e-12, "reference stockholder density conservation");

  test::check_throws(
      [&] {
        (void)stockholder_reference_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.reference,
            {-0.5}, fixture.power, fixture.tolerance, fixture.upstream);
      },
      "reference stockholder charge size mismatch");
  test::check_throws(
      [&] {
        (void)stockholder_reference_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.reference,
            {0.0, 0.25}, fixture.power, fixture.tolerance, fixture.upstream);
      },
      "reference stockholder integer charge node");
  test::check_throws(
      [&] {
        (void)stockholder_reference_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.reference,
            {-1.0, 0.25}, fixture.power, fixture.tolerance, fixture.upstream);
      },
      "reference stockholder library endpoint");
  test::check_throws(
      [&] {
        (void)stockholder_reference_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.reference,
            {1.5, 0.25}, fixture.power, fixture.tolerance, fixture.upstream);
      },
      "reference stockholder outside library");
}

#ifdef DENSITYFORGE_USE_CUDA
void cuda_matches_cpu_and_reuses_workspace() {
  Fixture fixture;
  const auto cpu = stockholder_reference_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream);
  auto workspace = create_cuda_partition_workspace(
      fixture.system, fixture.grid, fixture.geometry, 10);
  const auto gpu = stockholder_reference_vjp_cuda(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream, workspace);
  check_vector_close(gpu.populations, cpu.populations, 1e-10,
                     "CUDA reference stockholder populations");
  check_vector_close(gpu.density_gradient, cpu.density_gradient, 1e-10,
                     "CUDA reference stockholder density gradient");
  check_vector_close(gpu.reference_charge_gradient,
                     cpu.reference_charge_gradient, 1e-10,
                     "CUDA reference stockholder charge gradient");
  check_vector_close(gpu.interpolation_fraction,
                     cpu.interpolation_fraction, 0.0,
                     "CUDA reference stockholder interpolation fraction");
  test::check(gpu.lower_reference_charge == cpu.lower_reference_charge,
              "CUDA reference stockholder lower nodes");
  test::check(gpu.upper_reference_charge == cpu.upper_reference_charge,
              "CUDA reference stockholder upper nodes");
  test::check_close(gpu.localized_power_gradient,
                    cpu.localized_power_gradient, 1e-10,
                    "CUDA reference stockholder power gradient");
  test::check(gpu.active_grid_points == cpu.active_grid_points &&
                  gpu.active_incidences == cpu.active_incidences,
              "CUDA reference stockholder active counts");
  for (std::size_t atom = 0; atom < fixture.system.size(); ++atom) {
    check_vector_close(gpu.profile_gradient[atom],
                       cpu.profile_gradient[atom], 1e-10,
                       "CUDA reference stockholder profile gradient");
  }
  test::check(gpu.derivative_mode ==
                  "fixed_geometry_reference_stockholder_vjp_cuda",
              "CUDA reference stockholder derivative mode");

  const std::vector<Real> second_upstream{1.0, -0.2};
  const auto second_cpu = stockholder_reference_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      second_upstream);
  const auto second_gpu = stockholder_reference_vjp_cuda(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      second_upstream, workspace);
  check_vector_close(second_gpu.populations, second_cpu.populations, 1e-10,
                     "reused CUDA reference stockholder populations");
  check_vector_close(second_gpu.density_gradient,
                     second_cpu.density_gradient, 1e-10,
                     "reused CUDA reference stockholder density gradient");
  check_vector_close(second_gpu.reference_charge_gradient,
                     second_cpu.reference_charge_gradient, 1e-10,
                     "reused CUDA reference stockholder charge gradient");
}

void cuda_stateless_and_validation() {
  Fixture fixture;
  const auto cpu = stockholder_reference_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream);
  const auto gpu = stockholder_reference_vjp_cuda(
      fixture.system, fixture.grid, fixture.geometry, fixture.reference,
      fixture.reference_charges, fixture.power, fixture.tolerance,
      fixture.upstream);
  check_vector_close(gpu.reference_charge_gradient,
                     cpu.reference_charge_gradient, 1e-10,
                     "stateless CUDA reference stockholder charge gradient");

  test::check_throws(
      [&] {
        (void)stockholder_reference_vjp_cuda(
            fixture.system, fixture.grid, fixture.geometry, fixture.reference,
            fixture.reference_charges, fixture.power, fixture.tolerance,
            fixture.upstream, nullptr);
      },
      "null CUDA reference stockholder workspace");
  test::check_throws(
      [&] {
        (void)stockholder_reference_vjp_cuda(
            fixture.system, fixture.grid, fixture.geometry, fixture.reference,
            {0.0, 0.25}, fixture.power, fixture.tolerance, fixture.upstream);
      },
      "CUDA reference stockholder integer charge node");
}
#endif

}  // namespace

DF_TEST(stockholder_reference_vjp_forward_and_metadata) {
  forward_and_metadata();
}
DF_TEST(stockholder_reference_vjp_finite_difference) { finite_difference_checks(); }
DF_TEST(stockholder_reference_vjp_conservation_and_validation) {
  conservation_and_validation();
}

#ifdef DENSITYFORGE_USE_CUDA
DF_TEST(stockholder_reference_vjp_cuda_matches_cpu) {
  cuda_matches_cpu_and_reuses_workspace();
}
DF_TEST(stockholder_reference_vjp_cuda_stateless_and_validation) {
  cuda_stateless_and_validation();
}
#endif
