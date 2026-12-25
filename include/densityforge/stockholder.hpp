#pragma once

#include "densityforge/types.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace densityforge {

struct PartitionIncidence {
  std::size_t grid_index = 0;
  std::size_t shell = 0;
};

struct PartitionGeometry {
  std::vector<std::vector<PartitionIncidence>> incidences;
  std::size_t evaluated_images = 0;
};

struct ShellStatistics {
  std::vector<Real> sum_density;
  std::vector<Real> sum_weighted_density;
  std::vector<Real> sum_weighted_points;
  std::vector<std::size_t> sum_points;
};

struct ProfilePartitionResult {
  std::vector<Real> populations;
  std::vector<ShellStatistics> shells;
  std::map<std::string, Real> diagnostics;
};

struct CudaPartitionWorkspace;
using CudaPartitionWorkspacePtr = std::shared_ptr<CudaPartitionWorkspace>;

[[nodiscard]] PartitionGeometry
build_partition_geometry(const System &system, const DensityGrid &grid,
                         Real cutoff_bohr, std::size_t nshells);

[[nodiscard]] ProfilePartitionResult
partition_profiles(const System &system, const DensityGrid &grid,
                   const PartitionGeometry &geometry,
                   const std::vector<std::vector<Real>> &profiles,
                   Real localized_power = 1.0,
                   Real denominator_tolerance = 1e-10,
                   bool compute_shells = true, bool validate_inputs = true);

[[nodiscard]] ProfilePartitionResult partition_profiles_cuda(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry,
    const std::vector<std::vector<Real>> &profiles, Real localized_power = 1.0,
    Real denominator_tolerance = 1e-10, bool compute_shells = true);

[[nodiscard]] CudaPartitionWorkspacePtr
create_cuda_partition_workspace(const System &system, const DensityGrid &grid,
                                const PartitionGeometry &geometry,
                                std::size_t nshells);

[[nodiscard]] ProfilePartitionResult
partition_profiles_cuda(const System &system, const DensityGrid &grid,
                        const PartitionGeometry &geometry,
                        const std::vector<std::vector<Real>> &profiles,
                        Real localized_power, Real denominator_tolerance,
                        bool compute_shells, bool full_diagnostics,
                        CudaPartitionWorkspacePtr workspace);

struct ProfilePartitionVjpResult {
  std::vector<Real> populations;
  std::vector<Real> density_gradient;
  std::vector<std::vector<Real>> profile_gradient;
  Real localized_power_gradient = 0.0;
  std::size_t active_grid_points = 0;
  std::size_t active_incidences = 0;
  std::string derivative_mode = "fixed_geometry_stockholder_vjp";
};

struct StockholderStatisticsVjpResult {
  std::vector<Real> populations;
  std::vector<ShellStatistics> shells;
  std::vector<Real> density_gradient;
  std::vector<std::vector<Real>> profile_gradient;
  Real localized_power_gradient = 0.0;
  std::size_t active_grid_points = 0;
  std::size_t active_incidences = 0;
  std::string derivative_mode = "fixed_geometry_stockholder_statistics_vjp";
};

struct StockholderReferenceVjpResult {
  std::vector<Real> populations;
  std::vector<Real> density_gradient;
  std::vector<Real> reference_charge_gradient;
  Real localized_power_gradient = 0.0;
  std::vector<std::vector<Real>> profile_gradient;
  std::vector<Real> interpolation_fraction;
  std::vector<int> lower_reference_charge;
  std::vector<int> upper_reference_charge;
  std::size_t active_grid_points = 0;
  std::size_t active_incidences = 0;
  std::string derivative_mode = "fixed_geometry_reference_stockholder_vjp";
};

struct StockholderGeometryResponseResult {
  Real objective = 0.0;
  std::vector<Real> coordinate_gradient;
  std::vector<Real> cell_gradient;
  std::vector<bool> coordinate_topology_changed;
  std::vector<bool> cell_topology_changed;
  std::vector<std::size_t> coordinate_incidence_difference;
  std::vector<std::size_t> cell_incidence_difference;
  std::size_t baseline_incidence_count = 0;
  Real step = 0.0;
  std::string derivative_mode =
      "fixed_topology_finite_difference_geometry_response";
};

[[nodiscard]] ProfilePartitionVjpResult
partition_profiles_vjp(const System &system, const DensityGrid &grid,
                       const PartitionGeometry &geometry,
                       const std::vector<std::vector<Real>> &profiles,
                       Real localized_power, Real denominator_tolerance,
                       const std::vector<Real> &upstream_populations);

[[nodiscard]] StockholderStatisticsVjpResult partition_profiles_statistics_vjp(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry,
    const std::vector<std::vector<Real>> &profiles, Real localized_power,
    Real denominator_tolerance, const std::vector<Real> &upstream_populations,
    const std::vector<std::vector<Real>> &upstream_sum_density,
    const std::vector<std::vector<Real>> &upstream_sum_weighted_density,
    const std::vector<std::vector<Real>> &upstream_sum_weighted_points);

[[nodiscard]] ProfilePartitionVjpResult
partition_profiles_vjp_cuda(const System &system, const DensityGrid &grid,
                            const PartitionGeometry &geometry,
                            const std::vector<std::vector<Real>> &profiles,
                            Real localized_power, Real denominator_tolerance,
                            const std::vector<Real> &upstream_populations,
                            CudaPartitionWorkspacePtr workspace);

[[nodiscard]] ProfilePartitionVjpResult
partition_profiles_vjp_cuda(const System &system, const DensityGrid &grid,
                            const PartitionGeometry &geometry,
                            const std::vector<std::vector<Real>> &profiles,
                            Real localized_power, Real denominator_tolerance,
                            const std::vector<Real> &upstream_populations);

[[nodiscard]] StockholderReferenceVjpResult stockholder_reference_vjp(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry, const ReferenceLibrary &reference,
    const std::vector<Real> &reference_charges, Real localized_power,
    Real denominator_tolerance, const std::vector<Real> &upstream_populations);

[[nodiscard]] StockholderReferenceVjpResult stockholder_reference_vjp_cuda(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry, const ReferenceLibrary &reference,
    const std::vector<Real> &reference_charges, Real localized_power,
    Real denominator_tolerance, const std::vector<Real> &upstream_populations,
    CudaPartitionWorkspacePtr workspace);

[[nodiscard]] StockholderReferenceVjpResult stockholder_reference_vjp_cuda(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry, const ReferenceLibrary &reference,
    const std::vector<Real> &reference_charges, Real localized_power,
    Real denominator_tolerance, const std::vector<Real> &upstream_populations);

[[nodiscard]] StockholderGeometryResponseResult
stockholder_geometry_response(const System &system, const DensityGrid &grid,
                              const ReferenceLibrary &reference,
                              const std::vector<Real> &reference_charges,
                              Real localized_power, Real denominator_tolerance,
                              const std::vector<Real> &upstream_populations,
                              Real cutoff_bohr, std::size_t nshells, Real step);

[[nodiscard]] PartitionResult
stockholder_partition(const System &system, const DensityGrid &grid,
                      const ReferenceLibrary &reference,
                      const StockholderOptions &options = {});

} // namespace densityforge
