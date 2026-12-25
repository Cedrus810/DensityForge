#pragma once

#include "densityforge/types.hpp"

namespace densityforge {

[[nodiscard]] Vec3 add(const Vec3& a, const Vec3& b);
[[nodiscard]] Vec3 sub(const Vec3& a, const Vec3& b);
[[nodiscard]] Vec3 scale(const Vec3& a, Real s);
[[nodiscard]] Real dot(const Vec3& a, const Vec3& b);
[[nodiscard]] Real norm(const Vec3& a);
[[nodiscard]] Real determinant(const Mat3& m);
[[nodiscard]] std::optional<Mat3> inverse(const Mat3& m);
[[nodiscard]] Vec3 row_times_matrix(const Vec3& v, const Mat3& m);
[[nodiscard]] std::vector<Vec3> periodic_image_shifts(const System& system,
                                                     const Vec3& point,
                                                     const Vec3& atom_position,
                                                     Real cutoff);
void periodic_image_shifts(const System& system, const Vec3& point,
                           const Vec3& atom_position, Real cutoff,
                           std::vector<Vec3>& shifts);

}  // namespace densityforge
