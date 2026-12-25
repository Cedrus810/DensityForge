#pragma once

#include "densityforge/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace densityforge {

struct KappaRenormalizationResult {
  std::vector<std::vector<Real>> profile;
  std::vector<Real> renormalization;
  std::size_t exponential_updates = 0;
  std::size_t floor_updates = 0;
  std::size_t reset_updates = 0;
};

struct KappaRenormalizationVjpResult {
  std::vector<std::vector<Real>> profile;
  std::vector<Real> renormalization;
  std::vector<std::vector<Real>> profile_gradient;
  std::vector<Real> renormalization_gradient;
  std::vector<Real> valence_population_gradient;
  std::vector<Real> slope_gradient;
  std::size_t exponential_updates = 0;
  std::size_t floor_updates = 0;
  std::size_t reset_updates = 0;
  std::string derivative_mode = "fixed_branch_kappa_renormalization_vjp";
};

[[nodiscard]] KappaRenormalizationResult
kappa_renormalization(const std::vector<std::vector<Real>> &profile,
                      const std::vector<Real> &old_renormalization,
                      const std::vector<Real> &valence_population,
                      const std::vector<Real> &slope, Real tolerance);

[[nodiscard]] KappaRenormalizationVjpResult kappa_renormalization_vjp(
    const std::vector<std::vector<Real>> &profile,
    const std::vector<Real> &old_renormalization,
    const std::vector<Real> &valence_population, const std::vector<Real> &slope,
    Real tolerance, const std::vector<std::vector<Real>> &upstream_profile,
    const std::vector<Real> &upstream_renormalization);

} // namespace densityforge
