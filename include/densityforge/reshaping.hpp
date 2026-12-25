#pragma once

#include "densityforge/types.hpp"

#include <vector>

namespace densityforge {

struct ReshapeResult {
  std::vector<Real> density;
  int iterations = 1;
  Real integral_error = 0.0;
};

struct MonotonicQpVjpResult {
  std::vector<Real> density;
  std::vector<Real> density_gradient;
  std::vector<Real> weight_gradient;
  std::size_t active_constraints = 0;
  Real kkt_residual = 0.0;
  std::string derivative_mode = "fixed_active_set_monotonic_qp_vjp";
};

struct TailExponentialVjpResult {
  std::vector<Real> density;
  std::vector<Real> density_gradient;
  std::vector<Real> first_exp_gradient;
  std::vector<Real> second_exp_gradient;
  std::vector<Real> weight_gradient;
  Real root_coefficient = 0.0;
  Real root_residual = 0.0;
  std::size_t active_upper_constraints = 0;
  std::size_t active_lower_constraints = 0;
  std::string derivative_mode = "fixed_branch_tail_exponential_vjp";
};

[[nodiscard]] ReshapeResult monotonic_decay_reshape(
    const std::vector<Real>& density, const std::vector<Real>& integration_weight);

[[nodiscard]] ReshapeResult monotonic_decay_reshape_qp(
    const std::vector<Real>& density, const std::vector<Real>& integration_weight);

[[nodiscard]] MonotonicQpVjpResult monotonic_decay_reshape_qp_vjp(
    const std::vector<Real>& density, const std::vector<Real>& integration_weight,
    const std::vector<Real>& upstream_density);

[[nodiscard]] ReshapeResult tail_exponential_reshape(
    const std::vector<Real>& density, const std::vector<Real>& first_exp_const,
    const std::vector<Real>& second_exp_const,
    const std::vector<Real>& integration_weight);

[[nodiscard]] TailExponentialVjpResult tail_exponential_reshape_vjp(
    const std::vector<Real>& density, const std::vector<Real>& first_exp_const,
    const std::vector<Real>& second_exp_const, const std::vector<Real>& integration_weight,
    const std::vector<Real>& upstream_density);

}  // namespace densityforge
