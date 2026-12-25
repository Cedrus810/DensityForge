#pragma once

#include "densityforge/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace densityforge {

struct ConditionedReferenceResult {
  std::vector<std::vector<Real>> density;
  Real normalization = 0.0;
  std::size_t active_scaling_atoms = 0;
  std::size_t clamped_shells = 0;
};

struct ConditioningVjpResult {
  std::vector<std::vector<Real>> density;
  std::vector<std::vector<Real>> shell_sum_gradient;
  std::vector<Real> reference_charge_gradient;
  std::vector<Real> core_population_gradient;
  Real valence_electron_gradient = 0.0;
  Real normalization = 0.0;
  std::size_t active_scaling_atoms = 0;
  std::size_t clamped_shells = 0;
  std::string derivative_mode = "fixed_branch_conditioning_vjp";
};

[[nodiscard]] ConditionedReferenceResult condition_reference_density(
    const std::vector<std::vector<Real>> &shell_sum_density,
    const std::vector<std::vector<std::size_t>> &shell_point_count,
    Real volume_element, const std::vector<int> &atomic_number,
    const std::vector<int> &core_electrons,
    const std::vector<Real> &core_population,
    const std::vector<Real> &reference_charge, Real valence_electrons,
    Real charge_tolerance);

[[nodiscard]] ConditioningVjpResult condition_reference_density_vjp(
    const std::vector<std::vector<Real>> &shell_sum_density,
    const std::vector<std::vector<std::size_t>> &shell_point_count,
    Real volume_element, const std::vector<int> &atomic_number,
    const std::vector<int> &core_electrons,
    const std::vector<Real> &core_population,
    const std::vector<Real> &reference_charge, Real valence_electrons,
    Real charge_tolerance,
    const std::vector<std::vector<Real>> &upstream_density);

} // namespace densityforge
