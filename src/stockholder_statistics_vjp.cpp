#include "densityforge/stockholder.hpp"

#include <cmath>

namespace densityforge {
namespace {

Real raised_weight(Real weight, Real power) {
  if (power == 1.0)
    return weight;
  if (power == 4.0) {
    const Real squared = weight * weight;
    return squared * squared;
  }
  return std::pow(weight, power);
}

} // namespace

StockholderStatisticsVjpResult partition_profiles_statistics_vjp(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry,
    const std::vector<std::vector<Real>> &profiles, Real localized_power,
    Real denominator_tolerance, const std::vector<Real> &upstream_populations,
    const std::vector<std::vector<Real>> &upstream_sum_density,
    const std::vector<std::vector<Real>> &upstream_sum_weighted_density,
    const std::vector<std::vector<Real>> &upstream_sum_weighted_points) {
  system.validate();
  grid.validate();
  if (profiles.size() != system.size() ||
      geometry.incidences.size() != system.size() ||
      upstream_populations.size() != system.size() ||
      upstream_sum_density.size() != system.size() ||
      upstream_sum_weighted_density.size() != system.size() ||
      upstream_sum_weighted_points.size() != system.size()) {
    throw Error("stockholder statistics VJP input size mismatch");
  }
  if (!std::isfinite(localized_power) || localized_power <= 0.0 ||
      !std::isfinite(denominator_tolerance) || denominator_tolerance < 0.0) {
    throw Error(
        "stockholder statistics VJP requires valid power and tolerance");
  }

  std::size_t nshells = 0;
  for (const auto &profile : profiles) {
    if (profile.empty())
      throw Error("empty atom profile");
    if (nshells == 0) {
      nshells = profile.size();
    } else if (nshells != profile.size()) {
      throw Error("inconsistent atom profile shell counts");
    }
    for (Real value : profile) {
      if (!std::isfinite(value) || value < 0.0) {
        throw Error(
            "stockholder statistics VJP requires nonnegative finite profiles");
      }
      if (value == 0.0 && localized_power < 1.0) {
        throw Error("zero profile has a singular power derivative");
      }
    }
  }
  for (Real value : upstream_populations) {
    if (!std::isfinite(value))
      throw Error("non-finite population upstream");
  }
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (upstream_sum_density[atom].size() != nshells ||
        upstream_sum_weighted_density[atom].size() != nshells ||
        upstream_sum_weighted_points[atom].size() != nshells) {
      throw Error("stockholder statistics upstream shell count mismatch");
    }
    for (std::size_t shell = 0; shell < nshells; ++shell) {
      if (!std::isfinite(upstream_sum_density[atom][shell]) ||
          !std::isfinite(upstream_sum_weighted_density[atom][shell]) ||
          !std::isfinite(upstream_sum_weighted_points[atom][shell])) {
        throw Error("non-finite stockholder statistics upstream");
      }
    }
  }
  for (const auto &incidences : geometry.incidences) {
    for (const auto &incidence : incidences) {
      if (incidence.grid_index >= grid.size() || incidence.shell >= nshells) {
        throw Error("partition incidence index out of range");
      }
    }
  }

  std::vector<std::vector<Real>> powered_profiles = profiles;
  for (auto &profile : powered_profiles) {
    for (Real &value : profile)
      value = raised_weight(value, localized_power);
  }
  std::vector<Real> denominator(grid.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto &incidence : geometry.incidences[atom]) {
      denominator[incidence.grid_index] +=
          powered_profiles[atom][incidence.shell];
    }
  }

  StockholderStatisticsVjpResult result;
  result.populations.assign(system.size(), 0.0);
  result.shells.resize(system.size());
  for (auto &shells : result.shells) {
    shells.sum_density.assign(nshells, 0.0);
    shells.sum_weighted_density.assign(nshells, 0.0);
    shells.sum_weighted_points.assign(nshells, 0.0);
    shells.sum_points.assign(nshells, 0);
  }
  result.density_gradient.assign(grid.size(), 0.0);
  result.profile_gradient.assign(system.size(),
                                 std::vector<Real>(nshells, 0.0));
  for (Real value : denominator) {
    if (value > denominator_tolerance)
      ++result.active_grid_points;
  }

  std::vector<std::vector<Real>> local_adjoint(system.size());
  std::vector<Real> denominator_adjoint_sum(grid.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    local_adjoint[atom].assign(geometry.incidences[atom].size(), 0.0);
    for (std::size_t position = 0; position < geometry.incidences[atom].size();
         ++position) {
      const auto &incidence = geometry.incidences[atom][position];
      const std::size_t index = incidence.grid_index;
      const Real denom = denominator[index];
      if (denom <= denominator_tolerance)
        continue;
      const Real weight = powered_profiles[atom][incidence.shell];
      const Real fraction = weight / denom;
      const Real rho = grid.rho[index];
      const Real population_coefficient =
          grid.volume_element * upstream_populations[atom];
      const Real density_coefficient =
          population_coefficient + upstream_sum_density[atom][incidence.shell];
      const Real weighted_density_coefficient =
          upstream_sum_weighted_density[atom][incidence.shell];
      const Real weighted_points_coefficient =
          upstream_sum_weighted_points[atom][incidence.shell];
      const Real adjoint =
          rho * (density_coefficient +
                 2.0 * weighted_density_coefficient * fraction) +
          weighted_points_coefficient;
      local_adjoint[atom][position] = adjoint;
      denominator_adjoint_sum[index] += adjoint * fraction;
      result.density_gradient[index] +=
          density_coefficient * fraction +
          weighted_density_coefficient * fraction * fraction;
      result.populations[atom] += rho * fraction * grid.volume_element;
      auto &shells = result.shells[atom];
      shells.sum_density[incidence.shell] += rho * fraction;
      shells.sum_weighted_density[incidence.shell] += rho * fraction * fraction;
      shells.sum_weighted_points[incidence.shell] += fraction;
      ++shells.sum_points[incidence.shell];
      ++result.active_incidences;
    }
  }

  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (std::size_t position = 0; position < geometry.incidences[atom].size();
         ++position) {
      const auto &incidence = geometry.incidences[atom][position];
      const std::size_t index = incidence.grid_index;
      const Real denom = denominator[index];
      if (denom <= denominator_tolerance)
        continue;
      const Real weight = powered_profiles[atom][incidence.shell];
      const Real powered_gradient = local_adjoint[atom][position] / denom -
                                    denominator_adjoint_sum[index] / denom;
      const Real profile_value = profiles[atom][incidence.shell];
      Real profile_derivative = 0.0;
      if (localized_power == 1.0) {
        profile_derivative = 1.0;
      } else if (profile_value > 0.0) {
        profile_derivative =
            localized_power * std::pow(profile_value, localized_power - 1.0);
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

} // namespace densityforge
