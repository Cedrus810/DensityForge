#include "densityforge/conditioning.hpp"

#include "test_framework.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace densityforge;

struct Fixture {
  std::vector<std::vector<Real>> shell_sum{{2.0, 1.0, 0.5}, {0.1, 0.2, 0.0}};
  std::vector<std::vector<std::size_t>> shell_count{{2, 1, 2}, {1, 1, 0}};
  Real volume = 0.5;
  std::vector<int> atomic_number{2, 1};
  std::vector<int> core_electrons{0, 0};
  std::vector<Real> core_population{0.2, 0.1};
  std::vector<Real> reference_charge{0.2, -0.1};
  Real valence_electrons = 2.0;
  Real charge_tolerance = 0.2;
  std::vector<std::vector<Real>> upstream{{0.3, -0.8, 0.5}, {0.7, 0.2, -0.4}};
};

Real objective(const Fixture &input) {
  const auto forward = condition_reference_density(
      input.shell_sum, input.shell_count, input.volume, input.atomic_number,
      input.core_electrons, input.core_population, input.reference_charge,
      input.valence_electrons, input.charge_tolerance);
  Real value = 0.0;
  for (std::size_t atom = 0; atom < input.shell_sum.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.shell_sum[atom].size(); ++shell) {
      value += input.upstream[atom][shell] * forward.density[atom][shell];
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

void forward_and_mixed_branch_finite_difference() {
  Fixture input;
  const auto result = condition_reference_density_vjp(
      input.shell_sum, input.shell_count, input.volume, input.atomic_number,
      input.core_electrons, input.core_population, input.reference_charge,
      input.valence_electrons, input.charge_tolerance, input.upstream);
  const auto forward = condition_reference_density(
      input.shell_sum, input.shell_count, input.volume, input.atomic_number,
      input.core_electrons, input.core_population, input.reference_charge,
      input.valence_electrons, input.charge_tolerance);
  check_matrix_close(result.density, forward.density, 0.0,
                     "conditioning VJP forward density");
  test::check(result.active_scaling_atoms == 1,
              "conditioning mixed branch active atom count");
  test::check(result.clamped_shells == 0,
              "conditioning mixed branch clamp count");
  test::check_close(result.normalization, 1.25, 1e-14,
                    "conditioning normalization");

  constexpr Real step = 1e-6;
  for (std::size_t atom = 0; atom < input.shell_sum.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.shell_sum[atom].size(); ++shell) {
      if (input.shell_count[atom][shell] == 0)
        continue;
      auto plus = input;
      auto minus = input;
      plus.shell_sum[atom][shell] += step;
      minus.shell_sum[atom][shell] -= step;
      const Real numerical =
          (objective(plus) - objective(minus)) / (2.0 * step);
      test::check_close(result.shell_sum_gradient[atom][shell], numerical, 2e-8,
                        "conditioning shell sum finite difference");
    }

    auto charge_plus = input;
    auto charge_minus = input;
    charge_plus.reference_charge[atom] += step;
    charge_minus.reference_charge[atom] -= step;
    const Real numerical_charge =
        (objective(charge_plus) - objective(charge_minus)) / (2.0 * step);
    test::check_close(result.reference_charge_gradient[atom], numerical_charge,
                      2e-8, "conditioning reference charge finite difference");

    auto core_plus = input;
    auto core_minus = input;
    core_plus.core_population[atom] += step;
    core_minus.core_population[atom] -= step;
    const Real numerical_core =
        (objective(core_plus) - objective(core_minus)) / (2.0 * step);
    test::check_close(result.core_population_gradient[atom], numerical_core,
                      2e-8, "conditioning core population finite difference");
  }

  auto valence_plus = input;
  auto valence_minus = input;
  valence_plus.valence_electrons += step;
  valence_minus.valence_electrons -= step;
  const Real numerical_valence =
      (objective(valence_plus) - objective(valence_minus)) / (2.0 * step);
  test::check_close(result.valence_electron_gradient, numerical_valence, 2e-8,
                    "conditioning valence electron finite difference");
}

void electron_conservation_gradient() {
  Fixture input;
  input.reference_charge = {0.6, 0.4};
  input.charge_tolerance = 0.1;
  for (std::size_t atom = 0; atom < input.shell_count.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.shell_count[atom].size();
         ++shell) {
      input.upstream[atom][shell] =
          static_cast<Real>(input.shell_count[atom][shell]) * input.volume;
    }
  }
  const auto result = condition_reference_density_vjp(
      input.shell_sum, input.shell_count, input.volume, input.atomic_number,
      input.core_electrons, input.core_population, input.reference_charge,
      input.valence_electrons, input.charge_tolerance, input.upstream);
  test::check(result.active_scaling_atoms == input.shell_sum.size(),
              "conditioning conservation all atoms active");
  const Real inverse_normalization = 1.0 / result.normalization;
  for (std::size_t atom = 0; atom < input.shell_sum.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.shell_sum[atom].size(); ++shell) {
      if (input.shell_count[atom][shell] > 0) {
        test::check_close(result.shell_sum_gradient[atom][shell], input.volume,
                          1e-12, "conditioning conservation shell gradient");
      }
    }
    test::check_close(result.reference_charge_gradient[atom],
                      -inverse_normalization, 1e-12,
                      "conditioning conservation reference charge gradient");
    test::check_close(result.core_population_gradient[atom], 0.0, 1e-12,
                      "conditioning conservation core gradient");
  }
  test::check_close(result.valence_electron_gradient, -inverse_normalization,
                    1e-12, "conditioning conservation valence gradient");
  test::check_close(
      result.reference_charge_gradient[0] - result.reference_charge_gradient[1],
      0.0, 1e-12, "conditioning conservation charge-direction difference");
}

void strict_clamp_is_zero() {
  Fixture input;
  input.shell_sum = {{1.0}};
  input.shell_count = {{1}};
  input.atomic_number = {1};
  input.core_electrons = {0};
  input.core_population = {0.0};
  input.reference_charge = {3.0};
  input.valence_electrons = 1.0;
  input.charge_tolerance = 0.1;
  input.upstream = {{2.0}};
  const auto result = condition_reference_density_vjp(
      input.shell_sum, input.shell_count, input.volume, input.atomic_number,
      input.core_electrons, input.core_population, input.reference_charge,
      input.valence_electrons, input.charge_tolerance, input.upstream);
  test::check(result.clamped_shells == 1, "conditioning strict clamp count");
  test::check_close(result.density[0][0], 0.0, 0.0,
                    "conditioning strict clamp density");
  test::check_close(result.shell_sum_gradient[0][0], 0.0, 0.0,
                    "conditioning strict clamp shell gradient");
  test::check_close(result.reference_charge_gradient[0], 0.0, 0.0,
                    "conditioning strict clamp charge gradient");
  test::check_close(result.core_population_gradient[0], 0.0, 0.0,
                    "conditioning strict clamp core gradient");
  test::check_close(result.valence_electron_gradient, 0.0, 0.0,
                    "conditioning strict clamp valence gradient");
}

void invalid_and_weak_branches() {
  Fixture input;
  test::check_throws(
      [&] {
        (void)condition_reference_density_vjp({}, {}, input.volume, {}, {}, {},
                                              {}, input.valence_electrons,
                                              input.charge_tolerance, {});
      },
      "empty conditioning input");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.shell_sum[1][2] = 1.0;
        (void)condition_reference_density_vjp(
            invalid.shell_sum, invalid.shell_count, invalid.volume,
            invalid.atomic_number, invalid.core_electrons,
            invalid.core_population, invalid.reference_charge,
            invalid.valence_electrons, invalid.charge_tolerance,
            invalid.upstream);
      },
      "empty conditioning shell with nonzero sum");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.charge_tolerance = 1.75;
        (void)condition_reference_density_vjp(
            invalid.shell_sum, invalid.shell_count, invalid.volume,
            invalid.atomic_number, invalid.core_electrons,
            invalid.core_population, invalid.reference_charge,
            invalid.valence_electrons, invalid.charge_tolerance,
            invalid.upstream);
      },
      "weak conditioning activity branch");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.shell_sum = {{1.0}};
        invalid.shell_count = {{1}};
        invalid.atomic_number = {1};
        invalid.core_electrons = {0};
        invalid.core_population = {0.0};
        invalid.reference_charge = {1.0};
        invalid.valence_electrons = 1.0;
        invalid.charge_tolerance = 0.1;
        invalid.upstream = {{1.0}};
        (void)condition_reference_density_vjp(
            invalid.shell_sum, invalid.shell_count, invalid.volume,
            invalid.atomic_number, invalid.core_electrons,
            invalid.core_population, invalid.reference_charge,
            invalid.valence_electrons, invalid.charge_tolerance,
            invalid.upstream);
      },
      "weak conditioning clamp branch");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.upstream[0][0] = std::numeric_limits<Real>::infinity();
        (void)condition_reference_density_vjp(
            invalid.shell_sum, invalid.shell_count, invalid.volume,
            invalid.atomic_number, invalid.core_electrons,
            invalid.core_population, invalid.reference_charge,
            invalid.valence_electrons, invalid.charge_tolerance,
            invalid.upstream);
      },
      "nonfinite conditioning upstream");
}

} // namespace

DF_TEST(conditioning_vjp_forward_and_mixed_branch_finite_difference) {
  forward_and_mixed_branch_finite_difference();
}
DF_TEST(conditioning_vjp_electron_conservation) {
  electron_conservation_gradient();
}
DF_TEST(conditioning_vjp_strict_clamp_is_zero) { strict_clamp_is_zero(); }
DF_TEST(conditioning_vjp_rejects_invalid_and_weak_branches) {
  invalid_and_weak_branches();
}
