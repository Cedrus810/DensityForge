#include "densityforge/stockholder.hpp"

#include <cmath>

namespace densityforge {
namespace {

Real raised_weight(Real weight, Real power) {
  if (power == 1.0) return weight;
  if (power == 4.0) {
    const Real squared = weight * weight;
    return squared * squared;
  }
  return std::pow(weight, power);
}

}  // namespace

ProfilePartitionVjpResult partition_profiles_vjp(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, const std::vector<Real>& upstream_populations) {
  system.validate();
  grid.validate();
  if (profiles.size() != system.size() || geometry.incidences.size() != system.size() ||
      upstream_populations.size() != system.size()) {
    throw Error("profile/atom/geometry/upstream size mismatch");
  }
  if (!std::isfinite(localized_power) || localized_power <= 0.0 ||
      !std::isfinite(denominator_tolerance) || denominator_tolerance < 0.0) {
    throw Error("VJP requires positive finite localized power and nonnegative tolerance");
  }

  std::size_t nshells = 0;
  for (const auto& profile : profiles) {
    if (profile.empty()) throw Error("empty atom profile");
    if (nshells == 0) {
      nshells = profile.size();
    } else if (nshells != profile.size()) {
      throw Error("inconsistent atom profile shell counts");
    }
    for (Real value : profile) {
      if (!std::isfinite(value) || value < 0.0) {
        throw Error("VJP requires nonnegative finite profiles");
      }
      if (value == 0.0 && localized_power < 1.0) {
        throw Error("zero profile has a singular power derivative");
      }
    }
  }
  for (Real value : upstream_populations) {
    if (!std::isfinite(value)) throw Error("non-finite upstream population gradient");
  }
  for (const auto& incidences : geometry.incidences) {
    for (const auto& incidence : incidences) {
      if (incidence.grid_index >= grid.size() || incidence.shell >= nshells) {
        throw Error("partition incidence index out of range");
      }
    }
  }

  std::vector<std::vector<Real>> powered_profiles = profiles;
  for (auto& profile : powered_profiles) {
    for (Real& value : profile) value = raised_weight(value, localized_power);
  }

  std::vector<Real> denominator(grid.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      denominator[incidence.grid_index] +=
          powered_profiles[atom][incidence.shell];
    }
  }

  ProfilePartitionVjpResult result;
  result.populations.assign(system.size(), 0.0);
  result.density_gradient.assign(grid.size(), 0.0);
  result.profile_gradient.assign(
      system.size(), std::vector<Real>(nshells, 0.0));
  for (std::size_t index = 0; index < grid.size(); ++index) {
    if (denominator[index] > denominator_tolerance) {
      ++result.active_grid_points;
    }
  }

  std::vector<Real> upstream_fraction_sum(grid.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      const std::size_t index = incidence.grid_index;
      const Real denom = denominator[index];
      if (denom <= denominator_tolerance) continue;
      const Real fraction = powered_profiles[atom][incidence.shell] / denom;
      upstream_fraction_sum[index] += upstream_populations[atom] * fraction;
      ++result.active_incidences;
    }
  }

  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      const std::size_t index = incidence.grid_index;
      const Real denom = denominator[index];
      if (denom <= denominator_tolerance) continue;
      const Real weight = powered_profiles[atom][incidence.shell];
      const Real fraction = weight / denom;
      const Real rho = grid.rho[index];
      const Real upstream = upstream_populations[atom];
      result.populations[atom] += rho * fraction * grid.volume_element;
      result.density_gradient[index] +=
          upstream * fraction * grid.volume_element;

      const Real powered_gradient =
          rho * grid.volume_element *
          (upstream / denom - upstream_fraction_sum[index] / denom);
      const Real profile_value = profiles[atom][incidence.shell];
      Real profile_derivative = 0.0;
      if (localized_power == 1.0) {
        profile_derivative = 1.0;
      } else if (profile_value > 0.0) {
        profile_derivative = localized_power *
                             std::pow(profile_value, localized_power - 1.0);
      }
      result.profile_gradient[atom][incidence.shell] +=
          powered_gradient * profile_derivative;
      if (profile_value > 0.0) {
        result.localized_power_gradient +=
            powered_gradient * weight * std::log(profile_value);
      }
    }
  }
  return result;
}

}  // namespace densityforge
