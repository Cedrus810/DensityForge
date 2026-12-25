#include "densityforge/reshaping.hpp"

#include "reshaping_internal.hpp"

#include <algorithm>
#include <cmath>

namespace densityforge {
namespace {

constexpr Real kBranchTolerance = 1e-12;

Real dot(const std::vector<Real> &left, const std::vector<Real> &right) {
  Real value = 0.0;
  for (std::size_t k = 0; k < left.size(); ++k)
    value += left[k] * right[k];
  return value;
}

bool near_equality(Real left, Real right, Real scale) {
  return std::abs(left - right) <=
         kBranchTolerance * std::max<Real>(1.0, scale);
}

} // namespace

TailExponentialVjpResult tail_exponential_reshape_vjp(
    const std::vector<Real> &density, const std::vector<Real> &first_exp,
    const std::vector<Real> &second_exp, const std::vector<Real> &weight,
    const std::vector<Real> &upstream_density) {
  const std::size_t shell_count = density.size();
  if (shell_count == 0 || first_exp.size() != shell_count ||
      second_exp.size() != shell_count || weight.size() != shell_count ||
      upstream_density.size() != shell_count) {
    throw Error("invalid tail reshape VJP input sizes");
  }
  for (std::size_t k = 0; k < shell_count; ++k) {
    if (!(density[k] > 0.0) || !std::isfinite(density[k]) ||
        !(weight[k] > 0.0) || !std::isfinite(weight[k]) ||
        !std::isfinite(first_exp[k]) || first_exp[k] < 0.0 ||
        !std::isfinite(second_exp[k]) || second_exp[k] < 0.0 ||
        !std::isfinite(upstream_density[k])) {
      throw Error(
          "tail reshape VJP requires positive finite density and weight");
    }
  }

  const auto details = detail::tail_exponential_reshape_details(
      density, first_exp, second_exp, weight);
  if (!details.bracketed || details.first_stage.size() != shell_count ||
      details.second_stage.size() != shell_count ||
      details.first_branch.size() != shell_count ||
      details.second_lower_active.size() != shell_count) {
    throw Error("tail reshape VJP requires a regular bracketed root branch");
  }
  const Real integral_scale = std::max<Real>(1.0, details.first_integral);
  if (std::abs(details.root_residual) > 1e-8 * integral_scale ||
      !(details.second_integral > 1e-10)) {
    throw Error("tail reshape VJP root or normalization branch is not regular");
  }

  const auto &r = details.first_stage;
  const auto &v = details.second_stage;
  const Real coefficient = details.coefficient;
  std::vector<Real> sqrt_density(shell_count);
  std::vector<Real> r_coefficient_derivative(shell_count, 0.0);
  for (std::size_t k = 0; k < shell_count; ++k) {
    sqrt_density[k] = std::sqrt(density[k]);
  }
  for (std::size_t k = 0; k < shell_count; ++k) {
    const Real raw = density[k] + coefficient * sqrt_density[k];
    const Real scale = std::max<Real>(1.0, std::abs(raw));
    if (near_equality(raw, 0.0, scale)) {
      throw Error("tail reshape VJP zero-clamp branch is weakly active");
    }
    if (details.first_branch[k] == detail::TailFirstBranch::Raw) {
      r_coefficient_derivative[k] = sqrt_density[k];
    } else if (details.first_branch[k] == detail::TailFirstBranch::Upper) {
      if (k == 0)
        throw Error("invalid tail reshape upper branch");
      const Real limit = r[k - 1] * first_exp[k];
      if (near_equality(raw, limit, scale)) {
        throw Error("tail reshape VJP upper-bound branch is weakly active");
      }
      r_coefficient_derivative[k] =
          r_coefficient_derivative[k - 1] * first_exp[k];
    }
    if (k > 0) {
      const Real lower = v[k - 1] * second_exp[k];
      const Real lower_scale = std::max<Real>(1.0, std::abs(lower));
      if (near_equality(r[k], lower, lower_scale)) {
        throw Error("tail reshape VJP lower-bound branch is weakly active");
      }
    }
  }

  const Real root_coefficient_derivative =
      -dot(r_coefficient_derivative, weight);
  if (std::abs(root_coefficient_derivative) <=
      1e-12 * std::max<Real>(1.0, dot(sqrt_density, weight))) {
    throw Error("tail reshape VJP root derivative is singular");
  }

  TailExponentialVjpResult result;
  result.density = details.result.density;
  result.root_coefficient = coefficient;
  result.root_residual = details.root_residual;
  result.density_gradient.assign(shell_count, 0.0);
  result.first_exp_gradient.assign(shell_count, 0.0);
  result.second_exp_gradient.assign(shell_count, 0.0);
  result.weight_gradient.assign(shell_count, 0.0);

  const Real I = details.first_integral;
  const Real J = details.second_integral;
  const Real upstream_v = dot(upstream_density, v);
  std::vector<Real> bar_v(shell_count);
  for (std::size_t k = 0; k < shell_count; ++k) {
    bar_v[k] =
        (I / J) * upstream_density[k] - (upstream_v * I / (J * J)) * weight[k];
  }
  const Real direct_integral_adjoint = upstream_v / J;
  Real bar_I = direct_integral_adjoint;
  for (std::size_t k = 0; k < shell_count; ++k) {
    result.weight_gradient[k] = -(upstream_v * I / (J * J)) * v[k];
  }

  std::vector<Real> bar_r(shell_count, 0.0);
  for (std::size_t k = shell_count; k-- > 0;) {
    if (k == 0) {
      bar_r[0] += bar_v[0];
      continue;
    }
    if (details.second_lower_active[k]) {
      result.second_exp_gradient[k] += bar_v[k] * v[k - 1];
      bar_v[k - 1] += bar_v[k] * second_exp[k];
    } else {
      bar_r[k] += bar_v[k];
    }
  }

  const Real explicit_coefficient_gradient =
      dot(bar_r, r_coefficient_derivative);
  const Real multiplier =
      -explicit_coefficient_gradient / root_coefficient_derivative;
  for (std::size_t k = 0; k < shell_count; ++k) {
    bar_r[k] -= multiplier * weight[k];
    result.weight_gradient[k] += multiplier * (density[k] - r[k]);
  }
  bar_I += multiplier;

  for (std::size_t k = shell_count; k-- > 0;) {
    const auto branch = details.first_branch[k];
    if (branch == detail::TailFirstBranch::Zero)
      continue;
    if (branch == detail::TailFirstBranch::Raw) {
      result.density_gradient[k] +=
          bar_r[k] * (1.0 + coefficient / (2.0 * sqrt_density[k]));
    } else {
      result.first_exp_gradient[k] += bar_r[k] * r[k - 1];
      bar_r[k - 1] += bar_r[k] * first_exp[k];
    }
  }
  for (std::size_t k = 0; k < shell_count; ++k) {
    result.density_gradient[k] += bar_I * weight[k];
    result.weight_gradient[k] += direct_integral_adjoint * density[k];
    if (details.first_branch[k] == detail::TailFirstBranch::Upper) {
      ++result.active_upper_constraints;
    }
    if (details.second_lower_active[k]) {
      ++result.active_lower_constraints;
    }
  }
  return result;
}

} // namespace densityforge
