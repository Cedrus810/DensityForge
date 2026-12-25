#include "densityforge/stockholder.hpp"

#include "densityforge/reference.hpp"

#include <cmath>

namespace densityforge {
namespace {

StockholderReferenceVjpResult propagate_reference_gradient(
    const System& system, const ReferenceLibrary& reference,
    const std::vector<Real>& reference_charges,
    const ProfilePartitionVjpResult& partition) {
  StockholderReferenceVjpResult result;
  result.populations = partition.populations;
  result.density_gradient = partition.density_gradient;
  result.localized_power_gradient = partition.localized_power_gradient;
  result.profile_gradient = partition.profile_gradient;
  result.active_grid_points = partition.active_grid_points;
  result.active_incidences = partition.active_incidences;
  result.reference_charge_gradient.resize(system.size());
  result.interpolation_fraction.resize(system.size());
  result.lower_reference_charge.resize(system.size());
  result.upper_reference_charge.resize(system.size());

  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    const auto interpolation = reference_density_for_charge_vjp(
        reference, system.Z[atom], reference_charges[atom],
        partition.profile_gradient[atom]);
    result.reference_charge_gradient[atom] = interpolation.charge_gradient;
    result.interpolation_fraction[atom] = interpolation.fraction;
    result.lower_reference_charge[atom] = interpolation.lower_charge;
    result.upper_reference_charge[atom] = interpolation.upper_charge;
  }
  return result;
}

std::vector<std::vector<Real>> build_reference_profiles(
    const System& system, const ReferenceLibrary& reference,
    const std::vector<Real>& reference_charges) {
  std::vector<std::vector<Real>> profiles;
  profiles.reserve(system.size());
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    profiles.push_back(reference_density_for_charge(
        reference, system.Z[atom], reference_charges[atom]));
  }
  return profiles;
}

}  // namespace

StockholderReferenceVjpResult stockholder_reference_vjp(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const ReferenceLibrary& reference, const std::vector<Real>& reference_charges,
    Real localized_power, Real denominator_tolerance,
    const std::vector<Real>& upstream_populations) {
  system.validate();
  grid.validate();
  if (reference_charges.size() != system.size() ||
      upstream_populations.size() != system.size() ||
      geometry.incidences.size() != system.size()) {
    throw Error("reference charge/atom/geometry/upstream size mismatch");
  }
  for (Real charge : reference_charges) {
    if (!std::isfinite(charge)) throw Error("non-finite reference charge");
  }

  const auto profiles = build_reference_profiles(system, reference, reference_charges);

  const auto partition = partition_profiles_vjp(
      system, grid, geometry, profiles, localized_power, denominator_tolerance,
      upstream_populations);

  return propagate_reference_gradient(system, reference, reference_charges, partition);
}

StockholderReferenceVjpResult stockholder_reference_vjp_cuda(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const ReferenceLibrary& reference, const std::vector<Real>& reference_charges,
    Real localized_power, Real denominator_tolerance,
    const std::vector<Real>& upstream_populations,
    CudaPartitionWorkspacePtr workspace) {
  system.validate();
  grid.validate();
  if (!workspace) throw Error("CUDA reference stockholder workspace is null");
  if (reference_charges.size() != system.size() ||
      upstream_populations.size() != system.size() ||
      geometry.incidences.size() != system.size()) {
    throw Error("reference charge/atom/geometry/upstream size mismatch");
  }
  for (Real charge : reference_charges) {
    if (!std::isfinite(charge)) throw Error("non-finite reference charge");
  }
  const auto profiles = build_reference_profiles(system, reference, reference_charges);
  const auto partition = partition_profiles_vjp_cuda(
      system, grid, geometry, profiles, localized_power, denominator_tolerance,
      upstream_populations, std::move(workspace));
  auto result = propagate_reference_gradient(system, reference, reference_charges,
                                             partition);
  result.derivative_mode = "fixed_geometry_reference_stockholder_vjp_cuda";
  return result;
}

StockholderReferenceVjpResult stockholder_reference_vjp_cuda(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const ReferenceLibrary& reference, const std::vector<Real>& reference_charges,
    Real localized_power, Real denominator_tolerance,
    const std::vector<Real>& upstream_populations) {
  system.validate();
  grid.validate();
  if (reference_charges.size() != system.size() ||
      upstream_populations.size() != system.size() ||
      geometry.incidences.size() != system.size()) {
    throw Error("reference charge/atom/geometry/upstream size mismatch");
  }
  const auto profiles = build_reference_profiles(system, reference, reference_charges);
  auto workspace = create_cuda_partition_workspace(
      system, grid, geometry, profiles.front().size());
  return stockholder_reference_vjp_cuda(
      system, grid, geometry, reference, reference_charges, localized_power,
      denominator_tolerance, upstream_populations, std::move(workspace));
}

}  // namespace densityforge
