#include "densityforge/conditioning.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace densityforge {
namespace {

constexpr Real kBranchTolerance = 1e-12;

struct ConditioningDetails {
  ConditionedReferenceResult result;
  std::vector<Real> population;
  std::vector<Real> target;
  std::vector<Real> scale;
  std::vector<bool> active;
  Real conditioned_valence = 0.0;
};

bool near_equality(Real left, Real right, Real scale) {
  return std::abs(left - right) <=
         kBranchTolerance * std::max<Real>(1.0, scale);
}

ConditioningDetails conditioning_details(
    const std::vector<std::vector<Real>> &shell_sum_density,
    const std::vector<std::vector<std::size_t>> &shell_point_count,
    Real volume_element, const std::vector<int> &atomic_number,
    const std::vector<int> &core_electrons,
    const std::vector<Real> &core_population,
    const std::vector<Real> &reference_charge, Real valence_electrons,
    Real charge_tolerance) {
  const std::size_t atom_count = shell_sum_density.size();
  if (atom_count == 0 || shell_point_count.size() != atom_count ||
      atomic_number.size() != atom_count ||
      core_electrons.size() != atom_count ||
      core_population.size() != atom_count ||
      reference_charge.size() != atom_count) {
    throw Error("invalid conditioning input sizes");
  }
  const std::size_t shell_count = shell_sum_density.front().size();
  if (shell_count == 0)
    throw Error("empty conditioning shell dimension");
  if (!(volume_element > 0.0) || !std::isfinite(volume_element) ||
      !(valence_electrons > 0.0) || !std::isfinite(valence_electrons) ||
      !(charge_tolerance >= 0.0) || !std::isfinite(charge_tolerance)) {
    throw Error("invalid conditioning scalar parameters");
  }

  ConditioningDetails details;
  details.population.assign(atom_count, 0.0);
  details.target.assign(atom_count, 0.0);
  details.scale.assign(atom_count, 0.0);
  details.active.assign(atom_count, false);
  details.result.density.assign(atom_count,
                                std::vector<Real>(shell_count, 0.0));

  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (shell_sum_density[atom].size() != shell_count ||
        shell_point_count[atom].size() != shell_count) {
      throw Error("inconsistent conditioning shell dimensions");
    }
    if (!std::isfinite(core_population[atom]) ||
        !std::isfinite(reference_charge[atom])) {
      throw Error("non-finite conditioning atom input");
    }
    Real shell_sum = 0.0;
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      const Real value = shell_sum_density[atom][shell];
      if (!std::isfinite(value)) {
        throw Error("non-finite conditioning shell sum");
      }
      if (shell_point_count[atom][shell] == 0 && value != 0.0) {
        throw Error("empty conditioning shell carries nonzero density sum");
      }
      shell_sum += value;
    }
    details.population[atom] = volume_element * shell_sum;
    details.conditioned_valence +=
        details.population[atom] - core_population[atom];
  }

  const Real valence_scale = std::max<Real>(1.0, valence_electrons);
  if (!(details.conditioned_valence > kBranchTolerance * valence_scale) ||
      !std::isfinite(details.conditioned_valence)) {
    throw Error("conditioning valence normalization is singular");
  }
  const Real normalization = valence_electrons / details.conditioned_valence;
  if (!std::isfinite(normalization)) {
    throw Error("non-finite conditioning normalization");
  }
  details.result.normalization = normalization;

  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    const Real population = details.population[atom];
    const Real activity_scale = std::max<Real>(
        1.0, std::max(std::abs(population), std::abs(charge_tolerance)));
    if (near_equality(population, charge_tolerance, activity_scale)) {
      throw Error("weakly active conditioning scaling branch");
    }
    const bool active = population > charge_tolerance;
    details.active[atom] = active;
    const Real numerator = static_cast<Real>(atomic_number[atom]) -
                           static_cast<Real>(core_electrons[atom]) -
                           reference_charge[atom];
    const Real target = numerator / normalization + core_population[atom];
    details.target[atom] = target;
    if (active) {
      ++details.result.active_scaling_atoms;
      if (!(population > 0.0) || !std::isfinite(target)) {
        throw Error("invalid active conditioning branch");
      }
      const Real scale = target / population;
      details.scale[atom] = scale;
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        const auto count = shell_point_count[atom][shell];
        if (count == 0)
          continue;
        const Real average =
            shell_sum_density[atom][shell] / static_cast<Real>(count);
        const Real candidate = average * scale;
        const Real clamp_scale = std::max<Real>(1.0, std::abs(candidate));
        if (near_equality(candidate, 0.0, clamp_scale)) {
          throw Error("weakly active conditioning nonnegative clamp");
        }
        if (candidate > 0.0) {
          details.result.density[atom][shell] = candidate;
        } else {
          ++details.result.clamped_shells;
        }
      }
    } else {
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        const auto count = shell_point_count[atom][shell];
        if (count > 0) {
          details.result.density[atom][shell] =
              shell_sum_density[atom][shell] / static_cast<Real>(count);
        }
      }
    }
  }
  return details;
}

} // namespace

ConditionedReferenceResult condition_reference_density(
    const std::vector<std::vector<Real>> &shell_sum_density,
    const std::vector<std::vector<std::size_t>> &shell_point_count,
    Real volume_element, const std::vector<int> &atomic_number,
    const std::vector<int> &core_electrons,
    const std::vector<Real> &core_population,
    const std::vector<Real> &reference_charge, Real valence_electrons,
    Real charge_tolerance) {
  return conditioning_details(shell_sum_density, shell_point_count,
                              volume_element, atomic_number, core_electrons,
                              core_population, reference_charge,
                              valence_electrons, charge_tolerance)
      .result;
}

ConditioningVjpResult condition_reference_density_vjp(
    const std::vector<std::vector<Real>> &shell_sum_density,
    const std::vector<std::vector<std::size_t>> &shell_point_count,
    Real volume_element, const std::vector<int> &atomic_number,
    const std::vector<int> &core_electrons,
    const std::vector<Real> &core_population,
    const std::vector<Real> &reference_charge, Real valence_electrons,
    Real charge_tolerance,
    const std::vector<std::vector<Real>> &upstream_density) {
  const auto details = conditioning_details(
      shell_sum_density, shell_point_count, volume_element, atomic_number,
      core_electrons, core_population, reference_charge, valence_electrons,
      charge_tolerance);
  const std::size_t atom_count = shell_sum_density.size();
  const std::size_t shell_count = shell_sum_density.front().size();
  if (upstream_density.size() != atom_count) {
    throw Error("conditioning upstream atom count mismatch");
  }
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (upstream_density[atom].size() != shell_count) {
      throw Error("conditioning upstream shell count mismatch");
    }
    for (Real value : upstream_density[atom]) {
      if (!std::isfinite(value))
        throw Error("non-finite conditioning upstream");
    }
  }

  ConditioningVjpResult result;
  result.density = details.result.density;
  result.normalization = details.result.normalization;
  result.active_scaling_atoms = details.result.active_scaling_atoms;
  result.clamped_shells = details.result.clamped_shells;
  result.shell_sum_gradient.assign(atom_count,
                                   std::vector<Real>(shell_count, 0.0));
  result.reference_charge_gradient.assign(atom_count, 0.0);
  result.core_population_gradient.assign(atom_count, 0.0);

  std::vector<Real> bar_population(atom_count, 0.0);
  Real bar_normalization = 0.0;
  const Real normalization = details.result.normalization;
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (!details.active[atom]) {
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        const auto count = shell_point_count[atom][shell];
        if (count > 0) {
          result.shell_sum_gradient[atom][shell] +=
              upstream_density[atom][shell] / static_cast<Real>(count);
        }
      }
      continue;
    }

    Real bar_scale = 0.0;
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      const auto count = shell_point_count[atom][shell];
      if (count == 0)
        continue;
      const Real average =
          shell_sum_density[atom][shell] / static_cast<Real>(count);
      const Real candidate = average * details.scale[atom];
      const Real bar_candidate =
          candidate > 0.0 ? upstream_density[atom][shell] : 0.0;
      result.shell_sum_gradient[atom][shell] +=
          bar_candidate * details.scale[atom] / static_cast<Real>(count);
      bar_scale += bar_candidate * average;
    }

    const Real population = details.population[atom];
    const Real bar_target = bar_scale / population;
    bar_population[atom] -=
        bar_scale * details.target[atom] / (population * population);
    const Real numerator = static_cast<Real>(atomic_number[atom]) -
                           static_cast<Real>(core_electrons[atom]) -
                           reference_charge[atom];
    bar_normalization -=
        bar_target * numerator / (normalization * normalization);
    result.reference_charge_gradient[atom] -= bar_target / normalization;
    result.core_population_gradient[atom] += bar_target;
  }

  result.valence_electron_gradient =
      bar_normalization / details.conditioned_valence;
  const Real bar_conditioned_valence =
      -bar_normalization * valence_electrons /
      (details.conditioned_valence * details.conditioned_valence);
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    bar_population[atom] += bar_conditioned_valence;
    result.core_population_gradient[atom] -= bar_conditioned_valence;
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      result.shell_sum_gradient[atom][shell] +=
          volume_element * bar_population[atom];
    }
  }
  return result;
}

} // namespace densityforge
