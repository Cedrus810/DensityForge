#include "densityforge/reshaping.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace densityforge {
namespace {

std::vector<Real> solve_dense_linear_system(
    std::vector<std::vector<Real>> matrix, std::vector<Real> rhs) {
  const std::size_t size = rhs.size();
  Real matrix_scale = 0.0;
  for (const auto& row : matrix) {
    if (row.size() != size) throw Error("singular KKT system");
    for (Real value : row) matrix_scale = std::max(matrix_scale, std::abs(value));
  }
  const Real pivot_tolerance =
      64.0 * std::numeric_limits<Real>::epsilon() *
      std::max<Real>(1.0, matrix_scale) * static_cast<Real>(size);

  for (std::size_t column = 0; column < size; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1; row < size; ++row) {
      if (std::abs(matrix[row][column]) > std::abs(matrix[pivot][column])) {
        pivot = row;
      }
    }
    if (!(std::abs(matrix[pivot][column]) > pivot_tolerance)) {
      throw Error("singular KKT system");
    }
    std::swap(matrix[column], matrix[pivot]);
    std::swap(rhs[column], rhs[pivot]);
    const Real diagonal = matrix[column][column];
    for (std::size_t entry = column; entry < size; ++entry) {
      matrix[column][entry] /= diagonal;
    }
    rhs[column] /= diagonal;
    for (std::size_t row = 0; row < size; ++row) {
      if (row == column) continue;
      const Real factor = matrix[row][column];
      if (factor == 0.0) continue;
      for (std::size_t entry = column; entry < size; ++entry) {
        matrix[row][entry] -= factor * matrix[column][entry];
      }
      rhs[row] -= factor * rhs[column];
    }
  }
  return rhs;
}

Real max_abs_difference(const std::vector<Real>& left,
                        const std::vector<Real>& right) {
  Real difference = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    difference = std::max(difference, std::abs(left[index] - right[index]));
  }
  return difference;
}

}  // namespace

MonotonicQpVjpResult monotonic_decay_reshape_qp_vjp(
    const std::vector<Real>& density, const std::vector<Real>& integration_weight,
    const std::vector<Real>& upstream_density) {
  const std::size_t shell_count = density.size();
  if (shell_count == 0 || integration_weight.size() != shell_count ||
      upstream_density.size() != shell_count) {
    throw Error("invalid monotonic QP VJP input sizes");
  }
  for (std::size_t k = 0; k < shell_count; ++k) {
    if (!(density[k] > 0.0) || !std::isfinite(density[k]) ||
        !(integration_weight[k] > 0.0) ||
        !std::isfinite(integration_weight[k]) ||
        !std::isfinite(upstream_density[k])) {
      throw Error("monotonic QP VJP requires positive finite density and weight");
    }
  }

  const auto forward = monotonic_decay_reshape_qp(density, integration_weight);
  std::vector<std::size_t> active_pairs;
  for (std::size_t k = 0; k + 1 < shell_count; ++k) {
    const Real scale = std::max<Real>(
        1.0, std::max(std::abs(forward.density[k]),
                      std::abs(forward.density[k + 1])));
    if (std::abs(forward.density[k] - forward.density[k + 1]) <=
        64.0 * std::numeric_limits<Real>::epsilon() * scale) {
      active_pairs.push_back(k);
    }
  }

  const std::size_t constraint_count = 1 + active_pairs.size();
  const std::size_t system_size = shell_count + constraint_count;
  std::vector<std::vector<Real>> kkt(
      system_size, std::vector<Real>(system_size, 0.0));
  std::vector<Real> rhs(system_size, 0.0);
  Real target = 0.0;
  for (std::size_t k = 0; k < shell_count; ++k) {
    const Real curvature = integration_weight[k] / density[k];
    kkt[k][k] = curvature;
    rhs[k] = curvature * density[k];
    kkt[k][shell_count] = integration_weight[k];
    kkt[shell_count][k] = integration_weight[k];
    target += integration_weight[k] * density[k];
  }
  rhs[shell_count] = target;
  for (std::size_t index = 0; index < active_pairs.size(); ++index) {
    const std::size_t row = shell_count + 1 + index;
    const std::size_t k = active_pairs[index];
    kkt[k][row] = 1.0;
    kkt[k + 1][row] = -1.0;
    kkt[row][k] = 1.0;
    kkt[row][k + 1] = -1.0;
  }

  const auto solution = solve_dense_linear_system(kkt, rhs);
  const std::vector<Real> kkt_density(solution.begin(),
                                      solution.begin() + shell_count);
  Real forward_scale = 1.0;
  for (Real value : forward.density) {
    forward_scale = std::max(forward_scale, std::abs(value));
  }
  if (max_abs_difference(forward.density, kkt_density) > 1e-8 * forward_scale) {
    throw Error("active-set KKT forward does not match QP reshape");
  }

  Real multiplier_scale = std::abs(solution[shell_count]);
  for (std::size_t index = 0; index < active_pairs.size(); ++index) {
    multiplier_scale =
        std::max(multiplier_scale,
                 std::abs(solution[shell_count + 1 + index]));
  }
  const Real weak_multiplier_tolerance =
      1e-10 * std::max<Real>(1.0, multiplier_scale);
  for (std::size_t index = 0; index < active_pairs.size(); ++index) {
    if (std::abs(solution[shell_count + 1 + index]) <=
        weak_multiplier_tolerance) {
      throw Error("weakly active monotonic constraint is not differentiable");
    }
  }

  std::vector<Real> adjoint_rhs(system_size, 0.0);
  for (std::size_t k = 0; k < shell_count; ++k) adjoint_rhs[k] = upstream_density[k];
  const auto adjoint = solve_dense_linear_system(kkt, adjoint_rhs);

  MonotonicQpVjpResult result;
  result.density = forward.density;
  result.density_gradient.resize(shell_count);
  result.weight_gradient.resize(shell_count);
  result.active_constraints = active_pairs.size();
  const Real equality_multiplier = solution[shell_count];
  const Real equality_adjoint = adjoint[shell_count];
  for (std::size_t k = 0; k < shell_count; ++k) {
    const Real x = kkt_density[k];
    result.density_gradient[k] =
        adjoint[k] * integration_weight[k] * x / (density[k] * density[k]) +
        equality_adjoint * integration_weight[k];
    result.weight_gradient[k] =
        -adjoint[k] * ((x - density[k]) / density[k] + equality_multiplier) -
        equality_adjoint * (x - density[k]);
  }

  Real residual = 0.0;
  for (std::size_t row = 0; row < system_size; ++row) {
    Real value = -rhs[row];
    for (std::size_t column = 0; column < system_size; ++column) {
      value += kkt[row][column] * solution[column];
    }
    residual = std::max(residual, std::abs(value));
  }
  result.kkt_residual = residual;
  return result;
}

}  // namespace densityforge
