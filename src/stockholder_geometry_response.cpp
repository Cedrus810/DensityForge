#include "densityforge/stockholder.hpp"

#include "densityforge/reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace densityforge {
namespace {

struct TopologyComparison {
  bool changed = false;
  std::size_t difference = 0;
};

TopologyComparison compare_topology(const PartitionGeometry& baseline,
                                    const PartitionGeometry& perturbed) {
  TopologyComparison result;
  if (baseline.incidences.size() != perturbed.incidences.size()) {
    result.changed = true;
    result.difference = std::max(baseline.incidences.size(),
                                 perturbed.incidences.size());
    return result;
  }
  for (std::size_t atom = 0; atom < baseline.incidences.size(); ++atom) {
    const auto& left = baseline.incidences[atom];
    const auto& right = perturbed.incidences[atom];
    result.difference += left.size() > right.size()
                             ? left.size() - right.size()
                             : right.size() - left.size();
    const std::size_t common = std::min(left.size(), right.size());
    for (std::size_t position = 0; position < common; ++position) {
      if (left[position].grid_index != right[position].grid_index ||
          left[position].shell != right[position].shell) {
        ++result.difference;
      }
    }
  }
  result.changed = result.difference != 0;
  return result;
}

Real partition_objective(const System& system, const DensityGrid& grid,
                         const PartitionGeometry& geometry,
                         const std::vector<std::vector<Real>>& profiles,
                         Real localized_power, Real denominator_tolerance,
                         const std::vector<Real>& upstream_populations) {
  const auto partitioned = partition_profiles(
      system, grid, geometry, profiles, localized_power, denominator_tolerance,
      false, false);
  Real objective = 0.0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    objective += upstream_populations[atom] * partitioned.populations[atom];
  }
  return objective;
}

bool try_build_geometry(const System& system, const DensityGrid& grid,
                        Real cutoff_bohr, std::size_t nshells,
                        PartitionGeometry& geometry) {
  try {
    geometry = build_partition_geometry(system, grid, cutoff_bohr, nshells);
    return true;
  } catch (const Error&) {
    return false;
  }
}

}  // namespace

StockholderGeometryResponseResult stockholder_geometry_response(
    const System& system, const DensityGrid& grid,
    const ReferenceLibrary& reference, const std::vector<Real>& reference_charges,
    Real localized_power, Real denominator_tolerance,
    const std::vector<Real>& upstream_populations, Real cutoff_bohr,
    std::size_t nshells, Real step) {
  system.validate();
  grid.validate();
  if (reference_charges.size() != system.size() ||
      upstream_populations.size() != system.size()) {
    throw Error("reference charge/atom/upstream size mismatch");
  }
  if (!(cutoff_bohr > 0.0) || !std::isfinite(cutoff_bohr) || nshells == 0 ||
      !(step > 0.0) || !std::isfinite(step) ||
      !(localized_power > 0.0) || !std::isfinite(localized_power) ||
      !(denominator_tolerance >= 0.0) ||
      !std::isfinite(denominator_tolerance)) {
    throw Error("invalid stockholder geometry response parameters");
  }
  for (Real charge : reference_charges) {
    if (!std::isfinite(charge)) throw Error("non-finite reference charge");
  }
  for (Real upstream : upstream_populations) {
    if (!std::isfinite(upstream)) throw Error("non-finite upstream population");
  }

  std::vector<std::vector<Real>> profiles;
  profiles.reserve(system.size());
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    profiles.push_back(reference_density_for_charge(
        reference, system.Z[atom], reference_charges[atom]));
    if (profiles.back().size() != nshells) {
      throw Error("reference profile shell count differs from nshells");
    }
  }

  PartitionGeometry baseline_geometry;
  if (!try_build_geometry(system, grid, cutoff_bohr, nshells,
                          baseline_geometry)) {
    throw Error("cannot build baseline partition geometry");
  }
  StockholderGeometryResponseResult result;
  result.step = step;
  result.objective = partition_objective(
      system, grid, baseline_geometry, profiles, localized_power,
      denominator_tolerance, upstream_populations);
  for (const auto& incidences : baseline_geometry.incidences) {
    result.baseline_incidence_count += incidences.size();
  }

  const std::size_t coordinate_count = 3 * system.size();
  result.coordinate_gradient.assign(coordinate_count, 0.0);
  result.coordinate_topology_changed.assign(coordinate_count, false);
  result.coordinate_incidence_difference.assign(coordinate_count, 0);
  const Real undefined = std::numeric_limits<Real>::quiet_NaN();
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const std::size_t component = 3 * atom + axis;
      auto plus_system = system;
      auto minus_system = system;
      plus_system.R[atom][axis] += step;
      minus_system.R[atom][axis] -= step;
      PartitionGeometry plus_geometry;
      PartitionGeometry minus_geometry;
      const bool plus_ok = try_build_geometry(
          plus_system, grid, cutoff_bohr, nshells, plus_geometry);
      const bool minus_ok = try_build_geometry(
          minus_system, grid, cutoff_bohr, nshells, minus_geometry);
      std::size_t difference = 0;
      if (plus_ok) {
        difference = std::max(
            difference,
            compare_topology(baseline_geometry, plus_geometry).difference);
      } else {
        difference = std::max<std::size_t>(1, result.baseline_incidence_count);
      }
      if (minus_ok) {
        difference = std::max(
            difference,
            compare_topology(baseline_geometry, minus_geometry).difference);
      } else {
        difference = std::max<std::size_t>(1, result.baseline_incidence_count);
      }
      result.coordinate_incidence_difference[component] = difference;
      result.coordinate_topology_changed[component] = difference != 0;
      if (difference != 0) {
        result.coordinate_gradient[component] = undefined;
        continue;
      }
      const Real plus_objective = partition_objective(
          plus_system, grid, plus_geometry, profiles, localized_power,
          denominator_tolerance, upstream_populations);
      const Real minus_objective = partition_objective(
          minus_system, grid, minus_geometry, profiles, localized_power,
          denominator_tolerance, upstream_populations);
      result.coordinate_gradient[component] =
          (plus_objective - minus_objective) / (2.0 * step);
    }
  }

  if (system.cell.has_value()) {
    result.cell_gradient.assign(9, 0.0);
    result.cell_topology_changed.assign(9, false);
    result.cell_incidence_difference.assign(9, 0);
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t column = 0; column < 3; ++column) {
        const std::size_t component = 3 * row + column;
        auto plus_system = system;
        auto minus_system = system;
        (*plus_system.cell)[row][column] += step;
        (*minus_system.cell)[row][column] -= step;
        PartitionGeometry plus_geometry;
        PartitionGeometry minus_geometry;
        const bool plus_ok = try_build_geometry(
            plus_system, grid, cutoff_bohr, nshells, plus_geometry);
        const bool minus_ok = try_build_geometry(
            minus_system, grid, cutoff_bohr, nshells, minus_geometry);
        std::size_t difference = 0;
        if (plus_ok) {
          difference = std::max(
              difference,
              compare_topology(baseline_geometry, plus_geometry).difference);
        } else {
          difference = std::max<std::size_t>(1, result.baseline_incidence_count);
        }
        if (minus_ok) {
          difference = std::max(
              difference,
              compare_topology(baseline_geometry, minus_geometry).difference);
        } else {
          difference = std::max<std::size_t>(1, result.baseline_incidence_count);
        }
        result.cell_incidence_difference[component] = difference;
        result.cell_topology_changed[component] = difference != 0;
        if (difference != 0) {
          result.cell_gradient[component] = undefined;
          continue;
        }
        const Real plus_objective = partition_objective(
            plus_system, grid, plus_geometry, profiles, localized_power,
            denominator_tolerance, upstream_populations);
        const Real minus_objective = partition_objective(
            minus_system, grid, minus_geometry, profiles, localized_power,
            denominator_tolerance, upstream_populations);
        result.cell_gradient[component] =
            (plus_objective - minus_objective) / (2.0 * step);
      }
    }
  }
  return result;
}

}  // namespace densityforge
