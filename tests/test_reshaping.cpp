#include "test_framework.hpp"

#include "densityforge/reshaping.hpp"
#include "reshaping_qp_oracle.hpp"

#include <algorithm>
#include <cmath>

using namespace densityforge;

DF_TEST(monotonic_reshape_preserves_integral_and_decay) {
  const std::vector<Real> density{1.0, 3.0, 2.0, 0.5};
  const std::vector<Real> weight{1.0, 2.0, 1.0, 1.0};
  const auto result = monotonic_decay_reshape(density, weight);
  test::check(std::abs(result.integral_error) < 1e-8,
              "monotonic reshape integral error");
  for (std::size_t k = 0; k < result.density.size(); ++k) {
    test::check(result.density[k] >= 0.0, "monotonic reshape negativity");
    if (k > 0) {
      test::check(result.density[k] <= result.density[k - 1] + 1e-10,
                  "monotonic reshape decay constraint");
    }
  }
}

DF_TEST(compatibility_monotonic_reshape_skips_zero_weight_constraint) {
  const std::vector<Real> density{1.0, 3.0, 2.0};
  const std::vector<Real> weight{1.0, 0.0, 1.0};
  const auto result = monotonic_decay_reshape(density, weight);
  for (std::size_t k = 0; k < density.size(); ++k) {
    test::check_close(result.density[k], density[k], 1e-12,
                      "compatibility zero-weight shell should remain unchanged");
  }
  test::check_close(result.integral_error, 0.0, 1e-12,
                    "compatibility zero-weight integral residual");
}

DF_TEST(tail_reshape_preserves_integral_and_bounds) {
  const std::vector<Real> density{1.0, 2.0, 1.5, 0.5};
  const std::vector<Real> first_exp{1.0, 0.8, 0.8, 0.8};
  const std::vector<Real> second_exp{1.0, 0.5, 0.5, 0.5};
  const std::vector<Real> weight{1.0, 1.0, 1.0, 1.0};
  const auto result = tail_exponential_reshape(density, first_exp, second_exp, weight);
  test::check(std::abs(result.integral_error) < 1e-8,
              "tail reshape integral error");
  for (std::size_t k = 1; k < result.density.size(); ++k) {
    test::check(result.density[k] <= result.density[k - 1] * first_exp[k] + 1e-10,
                "tail reshape upper bound");
    test::check(result.density[k] >= result.density[k - 1] * second_exp[k] - 1e-10,
                "tail reshape lower bound");
  }
}

DF_TEST(compatibility_tail_reshape_zero_weight_rules) {
  const std::vector<Real> density{1.0, 3.0, 2.0};
  const std::vector<Real> first_exp{1.0, 0.1, 0.1};
  const std::vector<Real> second_exp{1.0, 0.5, 0.5};
  const std::vector<Real> weight{1.0, 0.0, 1.0};
  const auto result = tail_exponential_reshape(density, first_exp, second_exp, weight);

  test::check(std::abs(result.integral_error) < 1e-8,
              "zero-weight tail reshape integral error");
  test::check(result.density[1] > result.density[0] * first_exp[1] + 1e-10,
              "zero-weight shell must skip the first exponential upper bound");
  for (std::size_t k = 1; k < result.density.size(); ++k) {
    test::check(result.density[k] >= result.density[k - 1] * second_exp[k] - 1e-10,
                "second exponential lower bound must still apply");
  }
}

DF_TEST(monotonic_qp_reshape_matches_active_set_oracle) {
  struct Case {
    std::vector<Real> density;
    std::vector<Real> weight;
  };
  const std::vector<Case> cases{
      {{1.0, 3.0, 2.0, 0.5}, {1.0, 2.0, 1.0, 1.0}},
      {{1.0, 2.0, 1.5, 0.5}, {1.0, 1.0, 1.0, 1.0}},
      {{1.0, 0.1, 3.0, 0.2}, {1.0, 1.0, 1.0, 1.0}},
  };

  for (const auto& input : cases) {
    const auto result = monotonic_decay_reshape_qp(input.density, input.weight);
    const auto oracle = test::monotonic_decay_qp_oracle(input.density, input.weight);
    test::check(oracle.kkt_residual < 1e-8, "QP oracle KKT residual");
    test::check(std::abs(oracle.integral_error) < 1e-8,
                "QP oracle normalization residual");

    Real max_density_difference = 0.0;
    for (std::size_t k = 0; k < result.density.size(); ++k) {
      max_density_difference = std::max(
          max_density_difference,
          std::abs(result.density[k] - oracle.density[k]));
    }
    const Real result_objective =
        test::monotonic_qp_objective(result.density, input.density, input.weight);
    test::check_close(result_objective, oracle.objective, 1e-8,
                      "monotonic reshape objective differs from QP optimum");
    test::check(max_density_difference < 1e-6,
                "monotonic reshape density differs from QP optimum");
  }
}

DF_TEST(chargemol_monotonic_reshape_is_feasible_against_qp_oracle) {
  const std::vector<Real> density{1.0, 3.0, 2.0, 0.5};
  const std::vector<Real> weight{1.0, 2.0, 1.0, 1.0};
  const auto compatibility = monotonic_decay_reshape(density, weight);
  const auto oracle = test::monotonic_decay_qp_oracle(density, weight);
  const Real compatibility_objective =
      test::monotonic_qp_objective(compatibility.density, density, weight);

  test::check(std::abs(compatibility.integral_error) < 1e-8,
              "compatibility reshape must preserve the integral");
  for (std::size_t k = 0; k < density.size(); ++k) {
    test::check(compatibility.density[k] >= 0.0,
                "compatibility reshape must be nonnegative");
    if (k > 0) {
      test::check(compatibility.density[k] <= compatibility.density[k - 1] + 1e-10,
                  "compatibility reshape must be monotonic");
    }
  }
  test::check(compatibility_objective >= oracle.objective - 1e-10,
              "compatibility reshape cannot beat the exact QP optimum");
}

DF_TEST(monotonic_qp_reshape_matches_oracle_across_deterministic_cases) {
  for (int test_case = 0; test_case < 12; ++test_case) {
    const std::size_t n = static_cast<std::size_t>(1 + test_case % 6);
    std::vector<Real> density(n);
    std::vector<Real> weight(n);
    for (std::size_t k = 0; k < n; ++k) {
      density[k] = 0.2 + static_cast<Real>((k * 7 + test_case * 3) % 11) / 3.0;
      weight[k] = 0.5 + static_cast<Real>((k * 5 + test_case) % 7) / 4.0;
    }
    const auto result = monotonic_decay_reshape_qp(density, weight);
    const auto oracle = test::monotonic_decay_qp_oracle(density, weight);
    Real max_difference = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      max_difference = std::max(max_difference,
                                std::abs(result.density[k] - oracle.density[k]));
    }
    test::check(max_difference < 1e-8, "deterministic QP/oracle density mismatch");
    test::check_close(result.integral_error, 0.0, 1e-10,
                      "deterministic QP integral residual");
  }
}

DF_TEST(monotonic_qp_reshape_handles_zero_weight_shells) {
  const std::vector<Real> density{1.0, 3.0, 2.0, 0.5};
  const std::vector<Real> weight{1.0, 0.0, 1.0, 1.0};
  const auto result = monotonic_decay_reshape_qp(density, weight);
  test::check_close(result.integral_error, 0.0, 1e-10,
                    "zero-weight QP integral residual");
  for (std::size_t k = 0; k < density.size(); ++k) {
    test::check(result.density[k] >= 0.0, "zero-weight QP negativity");
    if (k > 0) {
      test::check(result.density[k] <= result.density[k - 1] + 1e-10,
                  "zero-weight QP monotonicity");
    }
  }
  test::check_close(result.density[1], result.density[2], 1e-10,
                    "zero-weight shell should use the inner active value");
}

DF_TEST(monotonic_qp_reshape_forces_zero_density_shell_to_zero) {
  const std::vector<Real> density{1.0, 0.0, 2.0, 0.5};
  const std::vector<Real> weight{1.0, 1.0, 1.0, 1.0};
  const auto result = monotonic_decay_reshape_qp(density, weight);
  test::check_close(result.density[0], 3.5, 1e-10, "forced-zero QP outer density");
  for (std::size_t k = 1; k < density.size(); ++k) {
    test::check_close(result.density[k], 0.0, 1e-10,
                      "forced-zero QP inner density");
  }
  test::check_close(result.integral_error, 0.0, 1e-10,
                    "forced-zero QP integral residual");
}

DF_TEST(monotonic_qp_reshape_rejects_invalid_inputs) {
  test::check_throws(
      [] { (void)monotonic_decay_reshape_qp({1.0, -0.1}, {1.0, 1.0}); },
      "negative QP density should fail");
  test::check_throws(
      [] { (void)monotonic_decay_reshape_qp({1.0, 2.0}, {1.0, -1.0}); },
      "negative QP weight should fail");
  test::check_throws(
      [] { (void)monotonic_decay_reshape_qp({1.0, 2.0}, {0.0, 0.0}); },
      "zero QP target should fail");
}
