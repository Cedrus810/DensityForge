#include "densityforge/reshaping.hpp"

#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace densityforge;

Real objective(const std::vector<Real> &density,
               const std::vector<Real> &first_exp,
               const std::vector<Real> &second_exp,
               const std::vector<Real> &weight,
               const std::vector<Real> &upstream) {
  const auto result =
      tail_exponential_reshape(density, first_exp, second_exp, weight);
  Real value = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    value += upstream[k] * result.density[k];
  }
  return value;
}

void check_vector_close(const std::vector<Real> &actual,
                        const std::vector<Real> &expected, Real tolerance,
                        const std::string &label) {
  test::check(actual.size() == expected.size(), label + " size mismatch");
  for (std::size_t k = 0; k < actual.size(); ++k) {
    test::check_close(actual[k], expected[k], tolerance,
                      label + " index " + std::to_string(k));
  }
}

void regular_branch_finite_difference() {
  const std::vector<Real> density{1.0, 2.0, 1.5, 0.5};
  const std::vector<Real> first_exp{1.0, 0.8, 0.8, 0.8};
  const std::vector<Real> second_exp{1.0, 0.5, 0.5, 0.5};
  const std::vector<Real> weight{1.0, 1.0, 1.0, 1.0};
  const std::vector<Real> upstream{0.3, -0.8, 0.5, 0.2};
  const auto result = tail_exponential_reshape_vjp(
      density, first_exp, second_exp, weight, upstream);
  const auto forward =
      tail_exponential_reshape(density, first_exp, second_exp, weight);
  check_vector_close(result.density, forward.density, 1e-13,
                     "tail VJP forward density");
  test::check(std::abs(result.root_residual) < 1e-8, "tail VJP root residual");
  test::check(result.active_upper_constraints > 0,
              "tail VJP regular case should activate upper bounds");
  test::check(result.active_lower_constraints == 0,
              "tail VJP regular case should not activate lower bounds");

  constexpr Real step = 1e-6;
  for (std::size_t k = 0; k < density.size(); ++k) {
    auto density_plus = density;
    auto density_minus = density;
    density_plus[k] += step;
    density_minus[k] -= step;
    const Real numerical_density =
        (objective(density_plus, first_exp, second_exp, weight, upstream) -
         objective(density_minus, first_exp, second_exp, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.density_gradient[k], numerical_density, 2e-7,
                      "tail VJP density finite difference");

    auto first_plus = first_exp;
    auto first_minus = first_exp;
    first_plus[k] += step;
    first_minus[k] -= step;
    const Real numerical_first =
        (objective(density, first_plus, second_exp, weight, upstream) -
         objective(density, first_minus, second_exp, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.first_exp_gradient[k], numerical_first, 2e-7,
                      "tail VJP first exponent finite difference");

    auto second_plus = second_exp;
    auto second_minus = second_exp;
    second_plus[k] += step;
    second_minus[k] -= step;
    const Real numerical_second =
        (objective(density, first_exp, second_plus, weight, upstream) -
         objective(density, first_exp, second_minus, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.second_exp_gradient[k], numerical_second, 2e-7,
                      "tail VJP second exponent finite difference");

    auto weight_plus = weight;
    auto weight_minus = weight;
    weight_plus[k] += step;
    weight_minus[k] -= step;
    const Real numerical_weight =
        (objective(density, first_exp, second_exp, weight_plus, upstream) -
         objective(density, first_exp, second_exp, weight_minus, upstream)) /
        (2.0 * step);
    test::check_close(result.weight_gradient[k], numerical_weight, 2e-7,
                      "tail VJP weight finite difference index " +
                          std::to_string(k));
  }
}

void multiple_lower_bounds_finite_difference() {
  const std::vector<Real> density{1.54829, 0.28, 2.89413, 0.769857, 0.894459};
  const std::vector<Real> first_exp{1.0, 1.18276, 0.451965, 0.291111, 1.03951};
  const std::vector<Real> second_exp{1.0, 0.0757614, 0.719981, 0.468297,
                                     0.730214};
  const std::vector<Real> weight{1.26519, 1.86183, 1.44857, 1.87833, 1.67129};
  const std::vector<Real> upstream{-0.0362402, 0.639142, 0.724214, -0.472842,
                                   0.924807};
  const auto result = tail_exponential_reshape_vjp(
      density, first_exp, second_exp, weight, upstream);
  test::check(result.active_upper_constraints == 3,
              "tail VJP multi-lower case upper-bound count");
  test::check(result.active_lower_constraints == 3,
              "tail VJP multi-lower case lower-bound count");

  constexpr Real step = 1e-6;
  for (std::size_t k = 0; k < density.size(); ++k) {
    auto density_plus = density;
    auto density_minus = density;
    density_plus[k] += step;
    density_minus[k] -= step;
    const Real numerical_density =
        (objective(density_plus, first_exp, second_exp, weight, upstream) -
         objective(density_minus, first_exp, second_exp, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.density_gradient[k], numerical_density, 2e-7,
                      "tail VJP multi-lower density finite difference");

    auto first_plus = first_exp;
    auto first_minus = first_exp;
    first_plus[k] += step;
    first_minus[k] -= step;
    const Real numerical_first =
        (objective(density, first_plus, second_exp, weight, upstream) -
         objective(density, first_minus, second_exp, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.first_exp_gradient[k], numerical_first, 2e-7,
                      "tail VJP multi-lower first exponent finite difference");

    auto second_plus = second_exp;
    auto second_minus = second_exp;
    second_plus[k] += step;
    second_minus[k] -= step;
    const Real numerical_second =
        (objective(density, first_exp, second_plus, weight, upstream) -
         objective(density, first_exp, second_minus, weight, upstream)) /
        (2.0 * step);
    test::check_close(result.second_exp_gradient[k], numerical_second, 2e-7,
                      "tail VJP multi-lower second exponent finite difference");

    auto weight_plus = weight;
    auto weight_minus = weight;
    weight_plus[k] += step;
    weight_minus[k] -= step;
    const Real numerical_weight =
        (objective(density, first_exp, second_exp, weight_plus, upstream) -
         objective(density, first_exp, second_exp, weight_minus, upstream)) /
        (2.0 * step);
    test::check_close(result.weight_gradient[k], numerical_weight, 2e-7,
                      "tail VJP multi-lower weight finite difference");
  }
}

void electron_conservation_gradient() {
  const std::vector<Real> density{1.0, 2.0, 1.5, 0.5};
  const std::vector<Real> first_exp{1.0, 0.8, 0.8, 0.8};
  const std::vector<Real> second_exp{1.0, 0.5, 0.5, 0.5};
  const std::vector<Real> weight{1.0, 1.0, 1.0, 1.0};
  const auto result = tail_exponential_reshape_vjp(density, first_exp,
                                                   second_exp, weight, weight);
  check_vector_close(result.density_gradient, weight, 1e-9,
                     "tail VJP electron conservation density gradient");
}

void invalid_and_weak_branches() {
  const std::vector<Real> density{1.0, 2.0, 1.5, 0.5};
  const std::vector<Real> first_exp{1.0, 0.8, 0.8, 0.8};
  const std::vector<Real> second_exp{1.0, 0.5, 0.5, 0.5};
  const std::vector<Real> weight{1.0, 1.0, 1.0, 1.0};
  const std::vector<Real> upstream{1.0, 1.0, 1.0, 1.0};
  test::check_throws(
      [&] { (void)tail_exponential_reshape_vjp({}, {}, {}, {}, {}); },
      "empty tail VJP input");
  test::check_throws(
      [&] {
        (void)tail_exponential_reshape_vjp({1.0, 0.0, 1.5, 0.5}, first_exp,
                                           second_exp, weight, upstream);
      },
      "zero tail VJP density");
  test::check_throws(
      [&] {
        (void)tail_exponential_reshape_vjp(density, first_exp, second_exp,
                                           {1.0, 0.0, 1.0, 1.0}, upstream);
      },
      "zero tail VJP weight");
  test::check_throws(
      [&] {
        (void)tail_exponential_reshape_vjp(density, first_exp, second_exp,
                                           weight, {1.0});
      },
      "tail VJP upstream size mismatch");
  test::check_throws(
      [&] {
        (void)tail_exponential_reshape_vjp(
            density, first_exp, second_exp, weight,
            {1.0, std::numeric_limits<Real>::infinity(), 1.0, 1.0});
      },
      "nonfinite tail VJP upstream");
}

} // namespace

DF_TEST(tail_reshape_vjp_regular_branch_finite_difference) {
  regular_branch_finite_difference();
}
DF_TEST(tail_reshape_vjp_multiple_lower_bounds_finite_difference) {
  multiple_lower_bounds_finite_difference();
}
DF_TEST(tail_reshape_vjp_electron_conservation) {
  electron_conservation_gradient();
}
DF_TEST(tail_reshape_vjp_rejects_invalid_inputs) {
  invalid_and_weak_branches();
}
