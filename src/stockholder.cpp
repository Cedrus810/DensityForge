#include "densityforge/stockholder.hpp"

#include "densityforge/reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace densityforge {
namespace {

constexpr Real kZeroTolerance = 1e-10;

}  // namespace

PartitionResult stockholder_partition(const System& system, const DensityGrid& grid,
                                      const ReferenceLibrary& reference,
                                      const StockholderOptions& options) {
  system.validate();
  grid.validate();
  StockholderOptions local_options = options;
  if (local_options.reference_charges.empty()) {
    local_options.reference_charges.assign(system.size(), 0.0);
  }
  if (local_options.reference_charges.size() != system.size()) {
    throw Error("reference charge count differs from atom count");
  }

  std::vector<std::vector<Real>> profiles;
  profiles.reserve(system.size());
  Real cutoff_bohr = 0.0;
  std::size_t nshells = 0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    const Real charge = local_options.reference_charges[atom];
    if (!std::isfinite(charge)) {
      throw Error("non-finite reference charge");
    }
    profiles.push_back(reference_density_for_charge(reference, system.Z[atom], charge));
    const auto& metadata = reference.at(system.Z[atom], 0);
    if (atom == 0) {
      cutoff_bohr = metadata.cutoff_bohr;
      nshells = metadata.shell_density.size();
    } else if (metadata.shell_density.size() != nshells ||
               std::abs(metadata.cutoff_bohr - cutoff_bohr) > kZeroTolerance) {
      throw Error("stockholder partition requires a common reference radial grid");
    }
  }

  const auto geometry = build_partition_geometry(system, grid, cutoff_bohr, nshells);
  auto partitioned = local_options.backend == ExecutionBackend::Cuda
                         ? [&]() {
                             auto workspace = create_cuda_partition_workspace(
                                 system, grid, geometry, profiles.front().size());
                             return partition_profiles_cuda(
                                 system, grid, geometry, profiles,
                                 local_options.localized_power, 1e-10,
                                 local_options.compute_radial, true,
                                 std::move(workspace));
                           }()
                         : partition_profiles(system, grid, geometry, profiles,
                                              local_options.localized_power, 1e-10,
                                              local_options.compute_radial, false);
  PartitionResult result;
  result.populations = std::move(partitioned.populations);
  result.diagnostics = std::move(partitioned.diagnostics);

  const Real integrated = grid.integrate();
  if (std::abs(result.diagnostics["negative_density_integral"]) >
      local_options.negative_density_integral_tolerance) {
    throw Error("grid density negative integral exceeds tolerance");
  }
  Real uncovered_factor = 1.0;
  if (local_options.uncovered_policy == UncoveredDensityPolicy::Error &&
      std::abs(result.diagnostics["uncovered_density_integral"]) >
          local_options.uncovered_tolerance) {
    throw Error("nonzero density lies outside all reference cutoffs");
  }
  if (local_options.uncovered_policy == UncoveredDensityPolicy::NormalizeToIntegrated &&
      std::abs(result.diagnostics["uncovered_density_integral"]) > 0.0) {
    const Real covered = integrated - result.diagnostics["uncovered_density_integral"];
    if (covered <= 0.0) {
      throw Error("cannot normalize uncovered density");
    }
    uncovered_factor = integrated / covered;
    for (Real& population : result.populations) {
      population *= uncovered_factor;
    }
    for (auto& shells : partitioned.shells) {
      for (Real& value : shells.sum_density) value *= uncovered_factor;
      for (Real& value : shells.sum_weighted_density) value *= uncovered_factor;
      for (Real& value : shells.sum_weighted_points) value *= uncovered_factor;
    }
  }

  Real target_factor = 1.0;
  if (local_options.target_electrons.has_value()) {
    Real total = 0.0;
    for (Real population : result.populations) total += population;
    if (total <= 0.0) throw Error("cannot normalize populations");
    target_factor = *local_options.target_electrons / total;
    for (Real& population : result.populations) population *= target_factor;
    for (auto& shells : partitioned.shells) {
      for (Real& value : shells.sum_density) value *= target_factor;
      for (Real& value : shells.sum_weighted_density) value *= target_factor;
      for (Real& value : shells.sum_weighted_points) value *= target_factor;
    }
  }

  result.charges.resize(system.size());
  Real charge_sum = 0.0;
  Real population_sum = 0.0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    const int core = system.n_core.empty() ? 0 : system.n_core[atom];
    const int effective_z = system.density_kind == DensityKind::PseudoValence
                                ? system.Z[atom] - core
                                : system.Z[atom];
    result.charges[atom] = static_cast<Real>(effective_z) - result.populations[atom];
    charge_sum += result.charges[atom];
    population_sum += result.populations[atom];
  }

  if (local_options.compute_radial) {
    result.radial_density.resize(system.size());
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      const auto& shells = partitioned.shells[atom];
      result.radial_density[atom].resize(shells.sum_density.size(), 0.0);
      for (std::size_t shell = 0; shell < shells.sum_density.size(); ++shell) {
        if (shells.sum_points[shell] > 0) {
          result.radial_density[atom][shell] =
              shells.sum_density[shell] / static_cast<Real>(shells.sum_points[shell]);
        }
      }
    }
  }

  result.diagnostics["uncovered_normalization_factor"] = uncovered_factor;
  result.diagnostics["target_normalization_factor"] = target_factor;
  result.diagnostics["partitioned_electrons"] = population_sum;
  result.diagnostics["population_conservation_error"] = population_sum - integrated;
  result.diagnostics["charge_sum"] = charge_sum;
  result.diagnostics["density_total_charge_error"] = charge_sum - system.total_charge;
  result.provenance["algorithm"] = "stockholder";
  result.provenance["reference_digest"] = reference.source_digest;
  result.provenance["precision"] = "float64";
  result.provenance["uncovered_policy"] =
      local_options.uncovered_policy == UncoveredDensityPolicy::Error
          ? "error"
          : "normalize_to_integrated";
  return result;
}

}  // namespace densityforge
