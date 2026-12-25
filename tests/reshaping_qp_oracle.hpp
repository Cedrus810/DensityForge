#pragma once

#include "densityforge/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace densityforge::test {

struct MonotonicQpOracleResult {
  std::vector<Real> density;
  std::vector<Real> multipliers;
  Real objective = 0.0;
  Real integral_error = 0.0;
  Real kkt_residual = 0.0;
  std::size_t active_constraints = 0;
};

inline std::vector<Real> solve_dense_linear_system(
    std::vector<std::vector<Real>> matrix, std::vector<Real> rhs) {
  const std::size_t n = rhs.size();
  for (std::size_t row = 0; row < n; ++row) {
    if (matrix[row].size() != n) {
      throw std::runtime_error("linear system matrix is not square");
    }
  }

  for (std::size_t column = 0; column < n; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1; row < n; ++row) {
      if (std::abs(matrix[row][column]) > std::abs(matrix[pivot][column])) {
        pivot = row;
      }
    }
    if (std::abs(matrix[pivot][column]) < 1e-13) {
      throw std::runtime_error("singular KKT system");
    }
    std::swap(matrix[column], matrix[pivot]);
    std::swap(rhs[column], rhs[pivot]);
    const Real diagonal = matrix[column][column];
    for (std::size_t entry = column; entry < n; ++entry) {
      matrix[column][entry] /= diagonal;
    }
    rhs[column] /= diagonal;
    for (std::size_t row = 0; row < n; ++row) {
      if (row == column) continue;
      const Real factor = matrix[row][column];
      if (factor == 0.0) continue;
      for (std::size_t entry = column; entry < n; ++entry) {
        matrix[row][entry] -= factor * matrix[column][entry];
      }
      rhs[row] -= factor * rhs[column];
    }
  }
  return rhs;
}

inline Real monotonic_qp_objective(const std::vector<Real>& density,
                                   const std::vector<Real>& base,
                                   const std::vector<Real>& weight) {
  Real objective = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    const Real delta = density[k] - base[k];
    objective += 0.5 * weight[k] * delta * delta / base[k];
  }
  return objective;
}

inline MonotonicQpOracleResult monotonic_decay_qp_oracle(
    const std::vector<Real>& base, const std::vector<Real>& weight) {
  const std::size_t n = base.size();
  if (n == 0 || n != weight.size() || n > 7) {
    throw std::runtime_error("QP oracle supports 1 to 7 positive radial shells");
  }
  Real target = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    if (!(base[k] > 0.0) || !(weight[k] >= 0.0) ||
        !std::isfinite(base[k]) || !std::isfinite(weight[k])) {
      throw std::runtime_error("QP oracle requires positive finite base and nonnegative weight");
    }
    target += base[k] * weight[k];
  }
  if (!(target > 0.0)) {
    throw std::runtime_error("QP oracle requires positive target integral");
  }

  std::vector<std::pair<std::vector<Real>, Real>> inequalities;
  for (std::size_t k = 0; k < n; ++k) {
    std::vector<Real> row(n, 0.0);
    row[k] = 1.0;
    inequalities.emplace_back(std::move(row), 0.0);
  }
  for (std::size_t k = 0; k + 1 < n; ++k) {
    std::vector<Real> row(n, 0.0);
    row[k] = 1.0;
    row[k + 1] = -1.0;
    inequalities.emplace_back(std::move(row), 0.0);
  }

  bool found = false;
  MonotonicQpOracleResult best;
  const std::size_t constraint_count = inequalities.size();
  const std::uint64_t subset_count = std::uint64_t{1} << constraint_count;
  for (std::uint64_t mask = 0; mask < subset_count; ++mask) {
    std::vector<std::vector<Real>> rows{weight};
    std::vector<Real> rhs{target};
    std::size_t active = 0;
    for (std::size_t j = 0; j < constraint_count; ++j) {
      if ((mask >> j) & 1U) {
        rows.push_back(inequalities[j].first);
        rhs.push_back(inequalities[j].second);
        ++active;
      }
    }

    const std::size_t m = rows.size();
    const std::size_t system_size = n + m;
    std::vector<std::vector<Real>> kkt(system_size,
                                       std::vector<Real>(system_size, 0.0));
    std::vector<Real> system_rhs(system_size, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      const Real curvature = weight[k] / base[k];
      kkt[k][k] = curvature;
      system_rhs[k] = curvature * base[k];
    }
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t column = 0; column < n; ++column) {
        kkt[column][n + row] = rows[row][column];
        kkt[n + row][column] = rows[row][column];
      }
      system_rhs[n + row] = rhs[row];
    }

    std::vector<Real> solution;
    try {
      solution = solve_dense_linear_system(std::move(kkt), std::move(system_rhs));
    } catch (const std::runtime_error&) {
      continue;
    }

    std::vector<Real> density(solution.begin(), solution.begin() + n);
    bool feasible = true;
    for (Real value : density) {
      if (!(value >= -1e-9)) feasible = false;
    }
    for (std::size_t k = 0; k + 1 < n; ++k) {
      if (density[k] - density[k + 1] < -1e-9) feasible = false;
    }
    Real integral = 0.0;
    for (std::size_t k = 0; k < n; ++k) integral += density[k] * weight[k];
    if (std::abs(integral - target) > 1e-8) feasible = false;
    if (!feasible) continue;

    const Real objective = monotonic_qp_objective(density, base, weight);
    if (found && objective >= best.objective - 1e-14) continue;

    Real residual = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      Real stationarity = weight[k] * (density[k] - base[k]) / base[k];
      for (std::size_t row = 0; row < m; ++row) {
        stationarity += rows[row][k] * solution[n + row];
      }
      residual = std::max(residual, std::abs(stationarity));
    }
    for (std::size_t row = 0; row < m; ++row) {
      Real equality = -rhs[row];
      for (std::size_t k = 0; k < n; ++k) equality += rows[row][k] * density[k];
      residual = std::max(residual, std::abs(equality));
    }

    best.density = std::move(density);
    best.multipliers.assign(solution.begin() + n, solution.end());
    best.objective = objective;
    best.integral_error = integral - target;
    best.kkt_residual = residual;
    best.active_constraints = active;
    found = true;
  }

  if (!found) {
    throw std::runtime_error("QP oracle found no feasible KKT solution");
  }
  return best;
}

}  // namespace densityforge::test
