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
    geometry = build_partition_geometry(system, grid, 1.6, 2);
    profiles = {{1.2, 0.7}, {0.8, 1.4}};
  }

  Real objective(const DensityGrid& density,
                 const std::vector<std::vector<Real>>& weights,
                 Real localized_power) {
    const auto result = partition_profiles(system, density, geometry, weights,
                                           localized_power, tolerance, false);
    Real value = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      value += upstream[atom] * result.populations[atom];
    }
    return value;
  }
};

void check_vector_close(const std::vector<Real>& actual,
                        const std::vector<Real>& expected,
                        Real tolerance, const std::string& label) {
  test::check(actual.size() == expected.size(), label + " size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    test::check_close(actual[i], expected[i], tolerance,
                      label + " index " + std::to_string(i));
  }
}

void finite_difference_checks() {
  Fixture fixture;
  const auto vjp = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
      fixture.power, fixture.tolerance, fixture.upstream);
  const auto forward = partition_profiles(fixture.system, fixture.grid,
                                           fixture.geometry, fixture.profiles,
                                           fixture.power, fixture.tolerance, false);
  check_vector_close(vjp.populations, forward.populations, 1e-14,
                     "VJP forward populations");

  constexpr Real step = 1e-6;
  for (std::size_t index = 0; index < fixture.grid.rho.size(); ++index) {
    auto plus = fixture.grid;
    auto minus = fixture.grid;
    plus.rho[index] += step;
    minus.rho[index] -= step;
    const Real numerical =
        (fixture.objective(plus, fixture.profiles, fixture.power) -
         fixture.objective(minus, fixture.profiles, fixture.power)) /
        (2.0 * step);
    test::check_close(vjp.density_gradient[index], numerical, 2e-9,
                      "density finite difference");
  }
  for (std::size_t atom = 0; atom < fixture.profiles.size(); ++atom) {
    for (std::size_t shell = 0; shell < fixture.profiles[atom].size(); ++shell) {
      auto plus = fixture.profiles;
      auto minus = fixture.profiles;
      plus[atom][shell] += step;
      minus[atom][shell] -= step;
      const Real numerical =
          (fixture.objective(fixture.grid, plus, fixture.power) -
           fixture.objective(fixture.grid, minus, fixture.power)) /
          (2.0 * step);
      test::check_close(vjp.profile_gradient[atom][shell], numerical, 2e-9,
                        "profile finite difference atom " + std::to_string(atom) +
                            " shell " + std::to_string(shell));
    }
  }
  const Real numerical_power =
      (fixture.objective(fixture.grid, fixture.profiles, fixture.power + step) -
       fixture.objective(fixture.grid, fixture.profiles, fixture.power - step)) /
      (2.0 * step);
  test::check_close(vjp.localized_power_gradient, numerical_power, 2e-9,
                    "power finite difference");
}

void conservation_and_zero_branches() {
  Fixture fixture;
  fixture.upstream = {1.0, 1.0};
  const auto vjp = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
      fixture.power, fixture.tolerance, fixture.upstream);
  test::check_close(std::accumulate(vjp.density_gradient.begin(),
                                    vjp.density_gradient.end(), 0.0),
                    fixture.grid.volume_element * vjp.active_grid_points, 1e-14,
                    "density gradient conservation");
  Real profile_sum = 0.0;
  for (const auto& profile : vjp.profile_gradient) {
    profile_sum += std::accumulate(profile.begin(), profile.end(), 0.0);
  }
  test::check_close(profile_sum, 0.0, 1e-14, "profile scale invariance");

  fixture.grid.rho = {1.0, 2.0, 3.0, 4.0};
  fixture.profiles = {{0.0, 0.0}, {0.0, 0.0}};
  fixture.power = 2.0;
  const auto zero = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
      fixture.power, fixture.tolerance, fixture.upstream);
  test::check(zero.active_grid_points == 0, "zero denominator active points");
  test::check(zero.active_incidences == 0, "zero denominator incidences");
  for (Real value : zero.density_gradient) {
    test::check_close(value, 0.0, 0.0, "uncovered density gradient");
  }
  for (const auto& profile : zero.profile_gradient) {
    for (Real value : profile) test::check(value == 0.0, "zero profile gradient");
  }
  test::check(zero.localized_power_gradient == 0.0, "zero power gradient");
}

void power_one_zero_profile_and_partial_uncovered() {
  Fixture fixture;
  fixture.power = 1.0;
  fixture.profiles = {{0.0, 0.7}, {0.8, 1.4}};
  const auto vjp = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
      fixture.power, fixture.tolerance, fixture.upstream);

  constexpr Real step = 1e-5;
  auto plus = fixture.profiles;
  auto half = fixture.profiles;
  plus[0][0] += step;
  half[0][0] += 0.5 * step;
  const Real base = fixture.objective(fixture.grid, fixture.profiles, fixture.power);
  const Real full_difference =
      (fixture.objective(fixture.grid, plus, fixture.power) - base) / step;
  const Real half_difference =
      (fixture.objective(fixture.grid, half, fixture.power) - base) / (0.5 * step);
  const Real numerical_profile = 2.0 * half_difference - full_difference;
  test::check_close(vjp.profile_gradient[0][0], numerical_profile, 2e-9,
                    "power-one zero profile one-sided derivative");
  const Real numerical_power =
      (fixture.objective(fixture.grid, fixture.profiles, fixture.power + step) -
       fixture.objective(fixture.grid, fixture.profiles, fixture.power - step)) /
      (2.0 * step);
  test::check_close(vjp.localized_power_gradient, numerical_power, 2e-9,
                    "power-one localized power derivative");

  for (auto& incidences : fixture.geometry.incidences) {
    incidences.erase(
        std::remove_if(incidences.begin(), incidences.end(),
                       [](const PartitionIncidence& incidence) {
                         return incidence.grid_index == 3;
                       }),
        incidences.end());
  }
  const auto partial = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
      fixture.power, fixture.tolerance, fixture.upstream);
  test::check(partial.active_grid_points == 3, "partial uncovered active count");
  test::check_close(partial.density_gradient[3], 0.0, 0.0,
                    "partial uncovered density gradient");
}

void duplicate_incidence_and_validation() {
  Fixture fixture;
  fixture.geometry.incidences[0].push_back({0, 0});
  const auto vjp = partition_profiles_vjp(
      fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
      fixture.power, fixture.tolerance, fixture.upstream);
  test::check(vjp.active_incidences > 0, "duplicate incidence active");
  constexpr Real step = 1e-6;
  auto plus = fixture.grid;
  plus.rho[0] += step;
  const Real numerical =
      (fixture.objective(plus, fixture.profiles, fixture.power) -
       fixture.objective(fixture.grid, fixture.profiles, fixture.power)) / step;
  test::check_close(vjp.density_gradient[0], numerical, 2e-8,
                    "duplicate incidence density gradient");

  fixture.profiles = {{0.0, 1.0}, {1.0, 1.0}};
  test::check_throws(
      [&] {
        static_cast<void>(partition_profiles_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
            0.5, fixture.tolerance, fixture.upstream));
      },
      "singular zero profile power");
  test::check_throws(
      [&] {
        static_cast<void>(partition_profiles_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
            -1.0, fixture.tolerance, fixture.upstream));
      },
      "negative localized power");
  fixture.geometry.incidences[0][0].shell = 2;
  test::check_throws(
      [&] {
        static_cast<void>(partition_profiles_vjp(
            fixture.system, fixture.grid, fixture.geometry, fixture.profiles,
            1.0, fixture.tolerance, fixture.upstream));
      },
      "incidence shell out of range");
}

}  // namespace

DF_TEST(differentiable_vjp_finite_difference) { finite_difference_checks(); }
DF_TEST(differentiable_vjp_conservation_and_zero) {
  conservation_and_zero_branches();
}
DF_TEST(differentiable_vjp_power_one_zero_and_partial) {
  power_one_zero_profile_and_partial_uncovered();
}
DF_TEST(differentiable_vjp_duplicates_and_validation) {
  duplicate_incidence_and_validation();
}
