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
  std::vector<std::vector<Real>> profiles;
  Real power = 1.7;
  Real tolerance = 1e-10;
  std::vector<Real> upstream_population{0.3, -0.8};
  std::vector<std::vector<Real>> upstream_density{{0.2, -0.4}, {0.7, 0.1}};
  std::vector<std::vector<Real>> upstream_weighted_density{{-0.3, 0.5},
                                                           {0.4, -0.2}};
  std::vector<std::vector<Real>> upstream_weighted_points{{0.6, -0.1},
                                                          {-0.5, 0.8}};

  Fixture() {
    system.Z = {1, 1};
    system.R = {{0.0, 0.0, 0.0}, {0.8, 0.0, 0.0}};
    system.total_charge = 0.0;
    grid.rho = {0.4, 1.1, 0.7, -0.2};
    grid.shape = {4, 1, 1};
    grid.grid_vectors = {{{0.5, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}}};
    grid.volume_element = 2.0;
    geometry = build_partition_geometry(system, grid, 1.6, 2);
    profiles = {{1.2, 0.7}, {0.8, 1.4}};
  }

  Real objective(const DensityGrid &density,
                 const std::vector<std::vector<Real>> &weights,
                 Real localized_power) {
    const auto result = partition_profiles(system, density, geometry, weights,
                                           localized_power, tolerance, true);
    Real value = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      value += upstream_population[atom] * result.populations[atom];
      for (std::size_t shell = 0; shell < weights[atom].size(); ++shell) {
        value += upstream_density[atom][shell] *
                     result.shells[atom].sum_density[shell] +
                 upstream_weighted_density[atom][shell] *
                     result.shells[atom].sum_weighted_density[shell] +
                 upstream_weighted_points[atom][shell] *
                     result.shells[atom].sum_weighted_points[shell];
      }
    }
    return value;
  }
};

void check_vector_close(const std::vector<Real> &actual,
                        const std::vector<Real> &expected, Real tolerance,
                        const std::string &label) {
  test::check(actual.size() == expected.size(), label + " size mismatch");
  for (std::size_t index = 0; index < actual.size(); ++index) {
    test::check_close(actual[index], expected[index], tolerance,
                      label + " index " + std::to_string(index));
  }
}

void forward_and_population_only_equivalence() {
  Fixture input;
  const auto result = partition_profiles_statistics_vjp(
      input.system, input.grid, input.geometry, input.profiles, input.power,
      input.tolerance, input.upstream_population, input.upstream_density,
      input.upstream_weighted_density, input.upstream_weighted_points);
  const auto forward =
      partition_profiles(input.system, input.grid, input.geometry,
                         input.profiles, input.power, input.tolerance, true);
  check_vector_close(result.populations, forward.populations, 1e-14,
                     "statistics VJP forward populations");
  for (std::size_t atom = 0; atom < input.system.size(); ++atom) {
    check_vector_close(result.shells[atom].sum_density,
                       forward.shells[atom].sum_density, 1e-14,
                       "statistics VJP forward sum density");
    check_vector_close(result.shells[atom].sum_weighted_density,
                       forward.shells[atom].sum_weighted_density, 1e-14,
                       "statistics VJP forward weighted density");
    check_vector_close(result.shells[atom].sum_weighted_points,
                       forward.shells[atom].sum_weighted_points, 1e-14,
                       "statistics VJP forward weighted points");
    test::check(result.shells[atom].sum_points ==
                    forward.shells[atom].sum_points,
                "statistics VJP forward point counts");
  }

  const std::vector<std::vector<Real>> zero(
      input.system.size(), std::vector<Real>(input.profiles[0].size(), 0.0));
  const auto statistics_population_only = partition_profiles_statistics_vjp(
      input.system, input.grid, input.geometry, input.profiles, input.power,
      input.tolerance, input.upstream_population, zero, zero, zero);
  const auto population_only = partition_profiles_vjp(
      input.system, input.grid, input.geometry, input.profiles, input.power,
      input.tolerance, input.upstream_population);
  check_vector_close(statistics_population_only.density_gradient,
                     population_only.density_gradient, 1e-14,
                     "statistics VJP population-only density");
  for (std::size_t atom = 0; atom < input.system.size(); ++atom) {
    check_vector_close(statistics_population_only.profile_gradient[atom],
                       population_only.profile_gradient[atom], 1e-14,
                       "statistics VJP population-only profile");
  }
  test::check_close(statistics_population_only.localized_power_gradient,
                    population_only.localized_power_gradient, 1e-14,
                    "statistics VJP population-only power");
}

void finite_difference_checks() {
  Fixture input;
  const auto result = partition_profiles_statistics_vjp(
      input.system, input.grid, input.geometry, input.profiles, input.power,
      input.tolerance, input.upstream_population, input.upstream_density,
      input.upstream_weighted_density, input.upstream_weighted_points);
  constexpr Real step = 1e-6;
  for (std::size_t index = 0; index < input.grid.rho.size(); ++index) {
    auto plus = input.grid;
    auto minus = input.grid;
    plus.rho[index] += step;
    minus.rho[index] -= step;
    const Real numerical =
        (input.objective(plus, input.profiles, input.power) -
         input.objective(minus, input.profiles, input.power)) /
        (2.0 * step);
    test::check_close(result.density_gradient[index], numerical, 2e-9,
                      "statistics VJP density finite difference");
  }
  for (std::size_t atom = 0; atom < input.profiles.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.profiles[atom].size(); ++shell) {
      auto plus = input.profiles;
      auto minus = input.profiles;
      plus[atom][shell] += step;
      minus[atom][shell] -= step;
      const Real numerical = (input.objective(input.grid, plus, input.power) -
                              input.objective(input.grid, minus, input.power)) /
                             (2.0 * step);
      test::check_close(result.profile_gradient[atom][shell], numerical, 2e-9,
                        "statistics VJP profile finite difference");
    }
  }
  const Real numerical_power =
      (input.objective(input.grid, input.profiles, input.power + step) -
       input.objective(input.grid, input.profiles, input.power - step)) /
      (2.0 * step);
  test::check_close(result.localized_power_gradient, numerical_power, 2e-9,
                    "statistics VJP power finite difference");
}

void conservation_and_duplicate_incidence() {
  Fixture input;
  input.upstream_population = {1.0, 1.0};
  const std::vector<std::vector<Real>> zero(
      input.system.size(), std::vector<Real>(input.profiles[0].size(), 0.0));
  const auto conserved = partition_profiles_statistics_vjp(
      input.system, input.grid, input.geometry, input.profiles, input.power,
      input.tolerance, input.upstream_population, zero, zero, zero);
  test::check_close(std::accumulate(conserved.density_gradient.begin(),
                                    conserved.density_gradient.end(), 0.0),
                    input.grid.volume_element * conserved.active_grid_points,
                    1e-14, "statistics VJP density conservation");
  Real profile_sum = 0.0;
  for (const auto &profile : conserved.profile_gradient) {
    profile_sum += std::accumulate(profile.begin(), profile.end(), 0.0);
  }
  test::check_close(profile_sum, 0.0, 1e-14,
                    "statistics VJP profile scale invariance");

  input.geometry.incidences[0].push_back({0, 0});
  const auto duplicate = partition_profiles_statistics_vjp(
      input.system, input.grid, input.geometry, input.profiles, input.power,
      input.tolerance, input.upstream_population, input.upstream_density,
      input.upstream_weighted_density, input.upstream_weighted_points);
  test::check(duplicate.active_incidences > conserved.active_incidences,
              "statistics VJP duplicate incidence active");
  constexpr Real step = 1e-6;
  auto plus = input.grid;
  plus.rho[0] += step;
  const Real numerical =
      (input.objective(plus, input.profiles, input.power) -
       input.objective(input.grid, input.profiles, input.power)) /
      step;
  test::check_close(duplicate.density_gradient[0], numerical, 2e-8,
                    "statistics VJP duplicate incidence density gradient");
}

void invalid_inputs() {
  Fixture input;
  std::vector<std::vector<Real>> zero(
      input.system.size(), std::vector<Real>(input.profiles[0].size(), 0.0));
  test::check_throws(
      [&] {
        (void)partition_profiles_statistics_vjp(
            input.system, input.grid, input.geometry, input.profiles,
            input.power, input.tolerance, {}, zero, zero, zero);
      },
      "statistics VJP population upstream size");
  test::check_throws(
      [&] {
        auto invalid = zero;
        invalid[0][0] = std::numeric_limits<Real>::infinity();
        (void)partition_profiles_statistics_vjp(
            input.system, input.grid, input.geometry, input.profiles,
            input.power, input.tolerance, input.upstream_population, invalid,
            zero, zero);
      },
      "statistics VJP nonfinite upstream");
  test::check_throws(
      [&] {
        auto invalid = input.profiles;
        invalid[0][0] = 0.0;
        (void)partition_profiles_statistics_vjp(
            input.system, input.grid, input.geometry, invalid, 0.5,
            input.tolerance, input.upstream_population, zero, zero, zero);
      },
      "statistics VJP singular zero profile power");
  test::check_throws(
      [&] {
        auto invalid = input.geometry;
        invalid.incidences[0][0].shell = 2;
        (void)partition_profiles_statistics_vjp(
            input.system, input.grid, invalid, input.profiles, input.power,
            input.tolerance, input.upstream_population, zero, zero, zero);
      },
      "statistics VJP incidence shell out of range");
}

} // namespace

DF_TEST(stockholder_statistics_vjp_forward_and_population_equivalence) {
  forward_and_population_only_equivalence();
}
DF_TEST(stockholder_statistics_vjp_finite_difference) {
  finite_difference_checks();
}
DF_TEST(stockholder_statistics_vjp_conservation_and_duplicate) {
  conservation_and_duplicate_incidence();
}
DF_TEST(stockholder_statistics_vjp_rejects_invalid_inputs) { invalid_inputs(); }
