#include "densityforge/reshaping.hpp"

#include "reshaping_qp_oracle.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace densityforge;

Real objective(const std::vector<Real>& density, const std::vector<Real>& weight,
               const std::vector<Real>& upstream) {
  const auto result = monotonic_decay_reshape_qp(density, weight);
  Real value = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    value += upstream[k] * result.density[k];
  }
  return value;
}

void check_vector_close(const std::vector<Real>& actual,
                        const std::vector<Real>& expected, Real tolerance,
                        const std::string& label) {
  test::check(actual.size() == expected.size(), label + " size mismatch");
  for (std::size_t k = 0; k < actual.size(); ++k) {
    test::check_close(actual[k], expected[k], tolerance,
                      label + " index " + std::to_string(k));
  }
}

void no_active_constraints() {
  const std::vector<Real> density{3.0, 2.0, 1.0};
  const std::vector<Real> weight{1.0, 2.0, 1.0};
  const std::vector<Real> upstream{0.3, -0.8, 0.5};
  const auto result = monotonic_decay_reshape_qp_vjp(density, weight, upstream);
  check_vector_close(result.density, density, 1e-13, "inactive QP density");
  check_vector_close(result.density_gradient, upstream, 1e-12,
                     "inactive QP density gradient");
  check_vector_close(result.weight_gradient, {0.0, 0.0, 0.0}, 1e-12,
                     "inactive QP weight gradient");
  test::check(result.active_constraints == 0, "inactive QP active count");
  test::check(result.kkt_residual < 1e-10, "inactive QP KKT residual");
}

void active_set_finite_difference() {
  const std::vector<Real> density{1.0, 3.0, 2.0, 0.5};
  const std::vector<Real> weight{1.0, 2.0, 1.0, 1.0};
  const std::vector<Real> upstream{0.3, -0.8, 0.5, 0.2};
  const auto result = monotonic_decay_reshape_qp_vjp(density, weight, upstream);
  const auto forward = monotonic_decay_reshape_qp(density, weight);
  check_vector_close(result.density, forward.density, 1e-13,
                     "active QP forward density");
  test::check(result.active_constraints > 0, "active QP constraints missing");
  test::check(result.kkt_residual < 1e-9, "active QP KKT residual");

  constexpr Real step = 1e-6;
  for (std::size_t k = 0; k < density.size(); ++k) {
    auto density_plus = density;
    auto density_minus = density;
    density_plus[k] += step;
    density_minus[k] -= step;
    const Real numerical_density =
        (objective(density_plus, weight, upstream) -
         objective(density_minus, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.density_gradient[k], numerical_density, 2e-8,
                      "active QP density finite difference");

    auto weight_plus = weight;
    auto weight_minus = weight;
    weight_plus[k] += step;
    weight_minus[k] -= step;
    const Real numerical_weight =
        (objective(density, weight_plus, upstream) -
         objective(density, weight_minus, upstream)) /
        (2.0 * step);
    test::check_close(result.weight_gradient[k], numerical_weight, 2e-8,
                      "active QP weight finite difference");
  }
}

void electron_conservation_gradient() {
  const std::vector<Real> density{1.0, 3.0, 2.0, 0.5};
  const std::vector<Real> weight{1.0, 2.0, 1.0, 1.0};
  const auto result = monotonic_decay_reshape_qp_vjp(density, weight, weight);
  check_vector_close(result.density_gradient, weight, 1e-11,
                     "QP electron conservation density gradient");
}

void deterministic_cases_match_oracle_and_finite_difference() {
  for (int test_case = 0; test_case < 12; ++test_case) {
    const std::size_t shell_count =
        static_cast<std::size_t>(1 + test_case % 7);
    std::vector<Real> density(shell_count);
    std::vector<Real> weight(shell_count);
    std::vector<Real> upstream(shell_count);
    for (std::size_t k = 0; k < shell_count; ++k) {
      density[k] =
          0.2 + static_cast<Real>((k * 7 + test_case * 3) % 11) / 3.0;
      weight[k] =
          0.5 + static_cast<Real>((k * 5 + test_case) % 7) / 4.0;
      upstream[k] = static_cast<Real>(static_cast<int>((k + test_case) % 5) - 2) /
                   3.0;
    }

    const auto result =
        monotonic_decay_reshape_qp_vjp(density, weight, upstream);
    const auto oracle = test::monotonic_decay_qp_oracle(density, weight);
    check_vector_close(result.density, oracle.density, 1e-8,
                       "deterministic QP VJP/oracle density");
    const Real result_objective = test::monotonic_qp_objective(
        result.density, density, weight);
    test::check_close(result_objective, oracle.objective, 1e-8,
                      "deterministic QP VJP/oracle objective");
    test::check(result.active_constraints == oracle.active_constraints,
                "deterministic QP VJP/oracle active constraint count");
    test::check(result.kkt_residual < 1e-8,
                "deterministic QP VJP KKT residual");

    constexpr Real step = 1e-6;
    for (std::size_t k = 0; k < shell_count; ++k) {
      auto density_plus = density;
      auto density_minus = density;
      density_plus[k] += step;
      density_minus[k] -= step;
      const Real numerical_density =
          (objective(density_plus, weight, upstream) -
           objective(density_minus, weight, upstream)) /
          (2.0 * step);
      test::check_close(result.density_gradient[k], numerical_density, 2e-7,
                        "deterministic QP density finite difference");

      auto weight_plus = weight;
      auto weight_minus = weight;
      weight_plus[k] += step;
      weight_minus[k] -= step;
      const Real numerical_weight =
          (objective(density, weight_plus, upstream) -
           objective(density, weight_minus, upstream)) /
          (2.0 * step);
      test::check_close(result.weight_gradient[k], numerical_weight, 2e-7,
                        "deterministic QP weight finite difference");
    }
  }
}

void weak_active_constraint_is_rejected() {
  test::check_throws(
      [&] {
        (void)monotonic_decay_reshape_qp_vjp({2.0, 1.0, 1.0},
                                            {1.0, 1.0, 1.0},
                                            {0.3, -0.8, 0.5});
      },
      "weakly active QP VJP constraint");
}

void invalid_inputs() {
  const std::vector<Real> density{1.0, 2.0};
  const std::vector<Real> weight{1.0, 1.0};
  const std::vector<Real> upstream{1.0, 1.0};
  test::check_throws(
      [&] { (void)monotonic_decay_reshape_qp_vjp({}, {}, {}); },
      "empty QP VJP input");
  test::check_throws(
      [&] { (void)monotonic_decay_reshape_qp_vjp({1.0, 0.0}, weight, upstream); },
      "zero QP VJP density");
  test::check_throws(
      [&] { (void)monotonic_decay_reshape_qp_vjp(density, {1.0, 0.0}, upstream); },
      "zero QP VJP weight");
  test::check_throws(
      [&] { (void)monotonic_decay_reshape_qp_vjp(density, weight, {1.0}); },
      "QP VJP upstream size mismatch");
  test::check_throws(
      [&] {
        (void)monotonic_decay_reshape_qp_vjp(
            density, weight, {1.0, std::numeric_limits<Real>::infinity()});
      },
      "nonfinite QP VJP upstream");
}

}  // namespace

DF_TEST(monotonic_qp_vjp_no_active_constraints) { no_active_constraints(); }
DF_TEST(monotonic_qp_vjp_active_set_finite_difference) {
  active_set_finite_difference();
}
DF_TEST(monotonic_qp_vjp_electron_conservation) {
  electron_conservation_gradient();
}
DF_TEST(monotonic_qp_vjp_deterministic_oracle_and_finite_difference) {
  deterministic_cases_match_oracle_and_finite_difference();
}
DF_TEST(monotonic_qp_vjp_rejects_weak_active_constraint) {
  weak_active_constraint_is_rejected();
}
DF_TEST(monotonic_qp_vjp_rejects_invalid_inputs) { invalid_inputs(); }
