#include "densityforge/geometry.hpp"

#include <cmath>
#include <limits>

namespace densityforge {
namespace {

bool close_to_zero(Real x, Real tol = 1e-14) { return std::abs(x) <= tol; }

}  // namespace

Vec3 add(const Vec3& a, const Vec3& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 sub(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec3 scale(const Vec3& a, Real s) { return {a[0] * s, a[1] * s, a[2] * s}; }

Real dot(const Vec3& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Real norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

Real determinant(const Mat3& m) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
         m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

std::optional<Mat3> inverse(const Mat3& m) {
  const Real det = determinant(m);
  if (close_to_zero(det)) {
    return std::nullopt;
  }
  const Real inv_det = 1.0 / det;
  Mat3 result{};
  result[0] = {(m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
               (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
               (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det};
  result[1] = {(m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
               (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
               (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det};
  result[2] = {(m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
               (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
               (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det};
  return result;
}

Vec3 row_times_matrix(const Vec3& v, const Mat3& m) {
  return {v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
          v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
          v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2]};
}

std::vector<Vec3> periodic_image_shifts(const System& system, const Vec3& point,
                                        const Vec3& atom_position, Real cutoff) {
  std::vector<Vec3> shifts;
  periodic_image_shifts(system, point, atom_position, cutoff, shifts);
  return shifts;
}

void periodic_image_shifts(const System& system, const Vec3& point,
                           const Vec3& atom_position, Real cutoff,
                           std::vector<Vec3>& shifts) {
  shifts.clear();
  const bool periodic = system.pbc[0] || system.pbc[1] || system.pbc[2];
  if (!periodic) {
    shifts.push_back(Vec3{0.0, 0.0, 0.0});
    return;
  }
  if (!system.cell.has_value()) {
    throw Error("periodic system requires a cell");
  }
  const auto inverse_cell = inverse(*system.cell);
  if (!inverse_cell) {
    throw Error("periodic cell is singular");
  }
  const Vec3 delta = sub(point, atom_position);
  const Vec3 fractional = row_times_matrix(delta, *inverse_cell);
  std::array<int, 3> lower{0, 0, 0};
  std::array<int, 3> upper{0, 0, 0};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (!system.pbc[axis]) {
      continue;
    }
    Real column_norm_squared = 0.0;
    for (std::size_t row = 0; row < 3; ++row) {
      column_norm_squared += (*inverse_cell)[row][axis] * (*inverse_cell)[row][axis];
    }
    const Real bound = cutoff * std::sqrt(column_norm_squared);
    lower[axis] = static_cast<int>(std::ceil(fractional[axis] - bound - 1e-12));
    upper[axis] = static_cast<int>(std::floor(fractional[axis] + bound + 1e-12));
  }

  shifts.clear();
  for (int n0 = lower[0]; n0 <= upper[0]; ++n0) {
    for (int n1 = lower[1]; n1 <= upper[1]; ++n1) {
      for (int n2 = lower[2]; n2 <= upper[2]; ++n2) {
        const Vec3 shift = add(scale((*system.cell)[0], static_cast<Real>(n0)),
                               add(scale((*system.cell)[1], static_cast<Real>(n1)),
                                   scale((*system.cell)[2], static_cast<Real>(n2))));
        if (norm(sub(delta, shift)) < cutoff) {
          shifts.push_back(shift);
        }
      }
    }
  }
}

}  // namespace densityforge