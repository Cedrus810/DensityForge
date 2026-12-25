#pragma once

#include "densityforge/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace densityforge {

struct WeightedSphericalAverageResult {
  std::vector<std::vector<Real>> density;
  std::vector<Real> slope;
  std::size_t nonempty_shells = 0;
  std::size_t empty_shells = 0;
};

struct WeightedSphericalAverageVjpResult {
  std::vector<std::vector<Real>> density;
  std::vector<Real> slope;
  std::vector<std::vector<Real>> sum_density_gradient;
  std::vector<std::vector<Real>> sum_weighted_density_gradient;
  std::vector<std::vector<Real>> sum_weighted_points_gradient;
  Real volume_element_gradient = 0.0;
  std::size_t nonempty_shells = 0;
  std::size_t empty_shells = 0;
  std::string derivative_mode = "fixed_topology_weighted_spherical_average_vjp";
};

[[nodiscard]] WeightedSphericalAverageResult weighted_spherical_average(
    const std::vector<std::vector<Real>> &sum_density,
    const std::vector<std::vector<Real>> &sum_weighted_density,
    const std::vector<std::vector<Real>> &sum_weighted_points,
    const std::vector<std::vector<std::size_t>> &sum_points,
    Real volume_element);

[[nodiscard]] WeightedSphericalAverageVjpResult weighted_spherical_average_vjp(
    const std::vector<std::vector<Real>> &sum_density,
    const std::vector<std::vector<Real>> &sum_weighted_density,
    const std::vector<std::vector<Real>> &sum_weighted_points,
    const std::vector<std::vector<std::size_t>> &sum_points,
    Real volume_element, const std::vector<std::vector<Real>> &upstream_density,
    const std::vector<Real> &upstream_slope);

} // namespace densityforge
