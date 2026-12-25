#include "densityforge/kappa.hpp"

#include "test_framework.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace densityforge;

struct Fixture {
  std::vector<std::vector<Real>> profile{{1.0, 2.0}, {0.5, 1.5}, {2.0, 0.75}};
  std::vector<Real> old_renormalization{2.0, 0.5, 1.5};
  std::vector<Real> valence_population{-0.5, 0.5, 0.2};
  std::vector<Real> slope{0.25, 0.25, 0.05};
  Real tolerance = 0.1;
  std::vector<std::vector<Real>> upstream{{0.3, -0.8}, {0.7, 0.2}, {-0.4, 0.6}};
  std::vector<Real> upstream_renormalization{0.9, -0.3, 0.5};
};

Real objective(const Fixture &input) {
  const auto forward = kappa_renormalization(
      input.profile, input.old_renormalization, input.valence_population,
      input.slope, input.tolerance);
  Real value = 0.0;
  for (std::size_t atom = 0; atom < input.profile.size(); ++atom) {
    value +=
        input.upstream_renormalization[atom] * forward.renormalization[atom];
    for (std::size_t shell = 0; shell < input.profile[atom].size(); ++shell) {
      value += input.upstream[atom][shell] * forward.profile[atom][shell];
    }
  }
  return value;
}

void check_matrix_close(const std::vector<std::vector<Real>> &actual,
                        const std::vector<std::vector<Real>> &expected,
                        Real tolerance, const std::string &label) {
  test::check(actual.size() == expected.size(), label + " atom size");
  for (std::size_t atom = 0; atom < actual.size(); ++atom) {
    test::check(actual[atom].size() == expected[atom].size(),
                label + " shell size");
    for (std::size_t shell = 0; shell < actual[atom].size(); ++shell) {
      test::check_close(actual[atom][shell], expected[atom][shell], tolerance,
                        label + " index " + std::to_string(atom) + "," +
                            std::to_string(shell));
    }
  }
}

void forward_and_finite_difference() {
  Fixture input;
  const auto result = kappa_renormalization_vjp(
      input.profile, input.old_renormalization, input.valence_population,
      input.slope, input.tolerance, input.upstream,
      input.upstream_renormalization);
  const auto forward = kappa_renormalization(
      input.profile, input.old_renormalization, input.valence_population,
      input.slope, input.tolerance);
  check_matrix_close(result.profile, forward.profile, 0.0,
                     "kappa VJP forward profile");
  test::check(result.exponential_updates == 1,
              "kappa exponential update count");
  test::check(result.floor_updates == 1, "kappa floor update count");
  test::check(result.reset_updates == 1, "kappa reset update count");
  test::check_close(forward.profile[0][0], std::exp(2.0), 1e-14,
                    "kappa exponential forward formula");
  test::check_close(forward.profile[1][0], 1.0, 1e-14,
                    "kappa floor forward formula");
  test::check_close(forward.profile[2][0], 2.0 / 1.5, 1e-14,
                    "kappa reset forward formula");

  constexpr Real step = 1e-6;
  for (std::size_t atom = 0; atom < input.profile.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.profile[atom].size(); ++shell) {
      auto profile_plus = input;
      auto profile_minus = input;
      profile_plus.profile[atom][shell] += step;
      profile_minus.profile[atom][shell] -= step;
      const Real numerical_profile =
          (objective(profile_plus) - objective(profile_minus)) / (2.0 * step);
      test::check_close(result.profile_gradient[atom][shell], numerical_profile,
                        2e-8, "kappa profile finite difference");
    }

    auto old_plus = input;
    auto old_minus = input;
    old_plus.old_renormalization[atom] += step;
    old_minus.old_renormalization[atom] -= step;
    const Real numerical_old =
        (objective(old_plus) - objective(old_minus)) / (2.0 * step);
    test::check_close(result.renormalization_gradient[atom], numerical_old,
                      2e-8, "kappa old renormalization finite difference");

    auto population_plus = input;
    auto population_minus = input;
    population_plus.valence_population[atom] += step;
    population_minus.valence_population[atom] -= step;
    const Real numerical_population =
        (objective(population_plus) - objective(population_minus)) /
        (2.0 * step);
    test::check_close(result.valence_population_gradient[atom],
                      numerical_population, 2e-8,
                      "kappa valence population finite difference");

    auto slope_plus = input;
    auto slope_minus = input;
    slope_plus.slope[atom] += step;
    slope_minus.slope[atom] -= step;
    const Real numerical_slope =
        (objective(slope_plus) - objective(slope_minus)) / (2.0 * step);
    test::check_close(result.slope_gradient[atom], numerical_slope, 2e-8,
                      "kappa slope finite difference");
  }
}

void invalid_and_weak_branches() {
  Fixture input;
  test::check_throws(
      [&] {
        (void)kappa_renormalization_vjp({}, {}, {}, {}, input.tolerance, {},
                                        {});
      },
      "empty kappa input");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.old_renormalization[0] = 0.0;
        (void)kappa_renormalization_vjp(
            invalid.profile, invalid.old_renormalization,
            invalid.valence_population, invalid.slope, invalid.tolerance,
            invalid.upstream, invalid.upstream_renormalization);
      },
      "zero kappa old renormalization");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.slope[2] = invalid.tolerance;
        (void)kappa_renormalization_vjp(
            invalid.profile, invalid.old_renormalization,
            invalid.valence_population, invalid.slope, invalid.tolerance,
            invalid.upstream, invalid.upstream_renormalization);
      },
      "weak kappa slope branch");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.valence_population[0] = 0.0;
        invalid.old_renormalization[0] = 1.0;
        (void)kappa_renormalization_vjp(
            invalid.profile, invalid.old_renormalization,
            invalid.valence_population, invalid.slope, invalid.tolerance,
            invalid.upstream, invalid.upstream_renormalization);
      },
      "weak kappa floor branch");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.valence_population[0] = -1e6;
        invalid.slope[0] = 1.0;
        (void)kappa_renormalization_vjp(
            invalid.profile, invalid.old_renormalization,
            invalid.valence_population, invalid.slope, invalid.tolerance,
            invalid.upstream, invalid.upstream_renormalization);
      },
      "overflow kappa exponential");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.upstream_renormalization[0] =
            std::numeric_limits<Real>::infinity();
        (void)kappa_renormalization_vjp(
            invalid.profile, invalid.old_renormalization,
            invalid.valence_population, invalid.slope, invalid.tolerance,
            invalid.upstream, invalid.upstream_renormalization);
      },
      "nonfinite kappa upstream renormalization");
}

} // namespace

DF_TEST(kappa_vjp_forward_and_finite_difference) {
  forward_and_finite_difference();
}
DF_TEST(kappa_vjp_rejects_invalid_and_weak_branches) {
  invalid_and_weak_branches();
}
