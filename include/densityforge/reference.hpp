#pragma once

#include "densityforge/types.hpp"

#include <filesystem>

namespace densityforge {

struct ReferenceLoadOptions {
  int cutoff_pm = 500;
  int nshells = 100;
};

struct CoreReconstructionResult {
  Real added_electrons = 0.0;
  std::vector<Real> added_electrons_per_atom;
};

struct ReferenceInterpolationVjpResult {
  std::vector<Real> density;
  Real charge_gradient = 0.0;
  std::vector<Real> lower_density_gradient;
  std::vector<Real> upper_density_gradient;
  Real fraction = 0.0;
  int lower_charge = 0;
  int upper_charge = 0;
  std::string derivative_mode = "fixed_adjacent_nodes_linear_vjp";
};

[[nodiscard]] ReferenceLibrary load_chargemol_reference(
    const std::filesystem::path& directory,
    const ReferenceLoadOptions& options = {});

[[nodiscard]] CoreReconstructionResult reconstruct_core_density(
    System& system, DensityGrid& grid, const ReferenceLibrary& reference);

[[nodiscard]] CoreReconstructionResult correct_core_density(
    System& system, DensityGrid& grid, const ReferenceLibrary& reference,
    std::vector<Real>& core_density,
    const std::vector<Real>& target_core_electrons);

[[nodiscard]] std::vector<Real> oxidation_density(const ReferenceLibrary& reference,
                                                 int atomic_number, int charge);

[[nodiscard]] std::vector<Real> reference_density_for_charge(
    const ReferenceLibrary& reference, int atomic_number, Real charge);

[[nodiscard]] ReferenceInterpolationVjpResult interpolate_reference_density_vjp(
    const std::vector<Real>& lower_density, const std::vector<Real>& upper_density,
    int lower_charge, int upper_charge, Real charge,
    const std::vector<Real>& upstream_density);

[[nodiscard]] ReferenceInterpolationVjpResult reference_density_for_charge_vjp(
    const ReferenceLibrary& reference, int atomic_number, Real charge,
    const std::vector<Real>& upstream_density);

}  // namespace densityforge
