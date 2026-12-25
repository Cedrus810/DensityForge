#pragma once

#include "densityforge/stockholder.hpp"
#include "densityforge/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace densityforge {

struct Ddec6ChainIteration {
  bool update_kappa = false;
  std::size_t completed_stage = 0;
  std::vector<Real> charges;
  std::vector<Real> valence_population;
  std::vector<Real> renormalization;
  Real normalization = 0.0;
};

struct Ddec6ChainVjpResult {
  std::vector<Real> charges;
  std::vector<Real> populations;
  std::vector<std::vector<Real>> final_profiles;
  std::vector<std::vector<Real>> radial_density;
  std::vector<Ddec6ChainIteration> iterations;

  std::vector<Real> density_gradient;
  std::vector<std::vector<Real>> initial_profile_gradient;
  std::vector<Real> reference_charge_gradient;
  std::vector<Real> core_population_gradient;
  Real valence_electron_gradient = 0.0;
  std::vector<std::vector<Real>> first_exp_gradient;
  std::vector<std::vector<Real>> second_exp_gradient;

  std::size_t completed_stages = 0;
  std::size_t kappa_updates = 0;
  std::string derivative_mode = "fixed_branch_ddec6_stage3_7_vjp";
};

[[nodiscard]] Ddec6ChainVjpResult ddec6_stage3_7_vjp(
    const System &system, const DensityGrid &grid,
    const PartitionGeometry &geometry,
    const std::vector<std::vector<Real>> &initial_profiles,
    const std::vector<Real> &reference_charges,
    const std::vector<Real> &core_population,
    const std::vector<std::vector<Real>> &first_exp,
    const std::vector<std::vector<Real>> &second_exp, Real valence_electrons,
    Real charge_tolerance, Real denominator_tolerance,
    const std::vector<bool> &kappa_schedule,
    const std::vector<Real> &upstream_charges,
    const std::vector<std::vector<Real>> &upstream_final_profiles);

} // namespace densityforge
