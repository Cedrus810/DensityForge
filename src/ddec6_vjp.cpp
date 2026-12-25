#include "densityforge/ddec6_vjp.hpp"

#include "densityforge/conditioning.hpp"
#include "densityforge/kappa.hpp"
#include "densityforge/reshaping.hpp"
#include "densityforge/weighted_average.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace densityforge {
namespace {

constexpr std::size_t kFinalStage = 7;

struct IterationState {
  bool update_kappa = false;
  std::size_t completed_stage = 0;
  std::vector<std::vector<Real>> profiles;
  ProfilePartitionResult partition;
  WeightedSphericalAverageResult average;
  std::vector<std::vector<Real>> weights;
  std::vector<Real> raw_population;
  std::vector<Real> population;
  std::vector<Real> charges;
  std::vector<Real> renormalization;
  Real normalization = 0.0;
};

Real sum(const std::vector<Real> &values) {
  Real result = 0.0;
  for (Real value : values)
    result += value;
  return result;
}

std::vector<Real> zeros(std::size_t size) {
  return std::vector<Real>(size, 0.0);
}

std::vector<std::vector<Real>> zeros(std::size_t atoms, std::size_t shells) {
  return std::vector<std::vector<Real>>(atoms, std::vector<Real>(shells, 0.0));
}

void validate_matrix(const std::vector<std::vector<Real>> &values,
                     std::size_t atoms, std::size_t shells, const char *name,
                     bool strictly_positive) {
  if (values.size() != atoms)
    throw Error(std::string("DDEC6 chain VJP invalid ") + name + " atom count");
  for (const auto &row : values) {
    if (row.size() != shells)
      throw Error(std::string("DDEC6 chain VJP inconsistent ") + name +
                  " shell count");
    for (Real value : row) {
      if (!std::isfinite(value) || (strictly_positive && !(value > 0.0))) {
        throw Error(std::string("DDEC6 chain VJP invalid ") + name + " value");
      }
    }
  }
}

void validate_vector(const std::vector<Real> &values, std::size_t size,
                     const char *name) {
  if (values.size() != size)
    throw Error(std::string("DDEC6 chain VJP invalid ") + name + " size");
  for (Real value : values) {
    if (!std::isfinite(value))
      throw Error(std::string("DDEC6 chain VJP non-finite ") + name);
  }
}

void add_scaled(std::vector<Real> &target, const std::vector<Real> &source,
                Real scale) {
  for (std::size_t index = 0; index < target.size(); ++index)
    target[index] += scale * source[index];
}

std::vector<std::vector<Real>>
collect_shell_statistics(const std::vector<ShellStatistics> &shells,
                         std::vector<Real> ShellStatistics::*member) {
  std::vector<std::vector<Real>> result;
  result.reserve(shells.size());
  for (const auto &atom : shells)
    result.push_back(atom.*member);
  return result;
}

std::vector<std::vector<std::size_t>>
collect_shell_points(const std::vector<ShellStatistics> &shells) {
  std::vector<std::vector<std::size_t>> result;
  result.reserve(shells.size());
  for (const auto &atom : shells)
    result.push_back(atom.sum_points);
  return result;
}

} // namespace

Ddec6ChainVjpResult ddec6_stage3_7_vjp(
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
    const std::vector<std::vector<Real>> &upstream_final_profiles) {
  system.validate();
  grid.validate();
  const std::size_t atom_count = system.size();
  if (atom_count == 0 || initial_profiles.empty() ||
      initial_profiles.front().empty())
    throw Error("DDEC6 chain VJP requires nonempty atoms and shells");
  const std::size_t shell_count = initial_profiles.front().size();
  validate_matrix(initial_profiles, atom_count, shell_count, "initial profiles",
                  true);
  validate_matrix(first_exp, atom_count, shell_count, "first exponents", false);
  validate_matrix(second_exp, atom_count, shell_count, "second exponents",
                  false);
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      if (first_exp[atom][shell] < 0.0 || second_exp[atom][shell] < 0.0)
        throw Error("DDEC6 chain VJP requires nonnegative exponents");
    }
  }
  validate_matrix(upstream_final_profiles, atom_count, shell_count,
                  "profile upstream", false);
  validate_vector(reference_charges, atom_count, "reference charges");
  validate_vector(core_population, atom_count, "core populations");
  validate_vector(upstream_charges, atom_count, "charge upstream");
  if (!(valence_electrons > 0.0) || !std::isfinite(valence_electrons) ||
      !(charge_tolerance > 0.0) || !std::isfinite(charge_tolerance) ||
      !(denominator_tolerance >= 0.0) ||
      !std::isfinite(denominator_tolerance)) {
    throw Error("DDEC6 chain VJP invalid scalar parameters");
  }
  for (Real value : grid.rho) {
    if (!(value > 0.0) || !std::isfinite(value))
      throw Error("DDEC6 chain VJP requires strictly positive finite density");
  }
  if (kappa_schedule.empty() || kappa_schedule.front() ||
      kappa_schedule.back()) {
    throw Error("DDEC6 chain VJP schedule must start and end with a stage");
  }
  if (std::count(kappa_schedule.begin(), kappa_schedule.end(), false) != 4)
    throw Error("DDEC6 chain VJP schedule must complete exactly four stages");

  std::vector<int> core_electrons = system.n_core;
  if (core_electrons.empty())
    core_electrons.assign(atom_count, 0);

  const auto zero_population = zeros(atom_count);
  const auto zero_shells = zeros(atom_count, shell_count);
  const auto initial_partition = partition_profiles_statistics_vjp(
      system, grid, geometry, initial_profiles, 1.0, denominator_tolerance,
      zero_population, zero_shells, zero_shells, zero_shells);

  std::vector<std::vector<std::size_t>> shell_counts(
      atom_count, std::vector<std::size_t>(shell_count));
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      shell_counts[atom][shell] =
          initial_partition.shells[atom].sum_points[shell];
    }
  }
  const auto conditioned = condition_reference_density_vjp(
      collect_shell_statistics(initial_partition.shells,
                               &ShellStatistics::sum_density),
      shell_counts, grid.volume_element, system.Z, core_electrons,
      core_population, reference_charges, valence_electrons, charge_tolerance,
      zero_shells);

  std::vector<std::vector<Real>> profiles(atom_count);
  std::vector<std::vector<Real>> weights(atom_count,
                                         std::vector<Real>(shell_count));
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      weights[atom][shell] =
          static_cast<Real>(shell_counts[atom][shell]) * grid.volume_element;
    }
    profiles[atom] =
        monotonic_decay_reshape_qp_vjp(conditioned.density[atom], weights[atom],
                                       zeros(shell_count))
            .density;
  }

  std::vector<Real> renormalization(atom_count, 1.0);
  std::vector<IterationState> states;
  states.reserve(kappa_schedule.size());
  std::size_t completed_stages = 3;
  std::size_t kappa_updates = 0;
  for (bool update_kappa : kappa_schedule) {
    IterationState state;
    state.update_kappa = update_kappa;
    state.completed_stage = completed_stages;
    state.profiles = profiles;
    const auto partition = partition_profiles_statistics_vjp(
        system, grid, geometry, profiles, 1.0, denominator_tolerance,
        zero_population, zero_shells, zero_shells, zero_shells);
    state.partition.populations = partition.populations;
    state.partition.shells = partition.shells;
    const auto average = weighted_spherical_average(
        collect_shell_statistics(partition.shells,
                                 &ShellStatistics::sum_density),
        collect_shell_statistics(partition.shells,
                                 &ShellStatistics::sum_weighted_density),
        collect_shell_statistics(partition.shells,
                                 &ShellStatistics::sum_weighted_points),
        collect_shell_points(partition.shells), grid.volume_element);
    state.average = average;
    state.weights.assign(atom_count, std::vector<Real>(shell_count));
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        state.weights[atom][shell] =
            static_cast<Real>(partition.shells[atom].sum_points[shell]) *
            grid.volume_element;
      }
    }
    state.raw_population.resize(atom_count);
    state.population.resize(atom_count);
    state.charges.resize(atom_count);
    state.renormalization = renormalization;
    Real raw_total = 0.0;
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      const Real population =
          grid.volume_element * sum(partition.shells[atom].sum_density) -
          core_population[atom];
      state.raw_population[atom] = population;
      raw_total += population;
    }
    if (!(raw_total > 0.0) || !std::isfinite(raw_total))
      throw Error("DDEC6 chain VJP singular population normalization");
    state.normalization = valence_electrons / raw_total;
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      state.population[atom] = state.normalization * state.raw_population[atom];
      state.charges[atom] = static_cast<Real>(system.Z[atom]) -
                            static_cast<Real>(core_electrons[atom]) -
                            state.population[atom];
    }

    if (update_kappa) {
      ++kappa_updates;
      const auto updated =
          kappa_renormalization(profiles, renormalization, state.population,
                                average.slope, charge_tolerance / 100.0);
      profiles = updated.profile;
      renormalization = updated.renormalization;
    } else {
      ++completed_stages;
      state.completed_stage = completed_stages;
      if (completed_stages < kFinalStage) {
        for (std::size_t atom = 0; atom < atom_count; ++atom) {
          profiles[atom] =
              tail_exponential_reshape(average.density[atom], first_exp[atom],
                                       second_exp[atom], state.weights[atom])
                  .density;
        }
      }
    }
    states.push_back(std::move(state));
  }

  Ddec6ChainVjpResult result;
  result.charges = states.back().charges;
  result.final_profiles = profiles;
  result.radial_density = states.back().average.density;
  result.completed_stages = completed_stages;
  result.kappa_updates = kappa_updates;
  result.populations.resize(atom_count);
  result.density_gradient.assign(grid.size(), 0.0);
  result.initial_profile_gradient = zeros(atom_count, shell_count);
  result.reference_charge_gradient = zeros(atom_count);
  result.core_population_gradient = zeros(atom_count);
  result.first_exp_gradient = zeros(atom_count, shell_count);
  result.second_exp_gradient = zeros(atom_count, shell_count);
  for (const auto &state : states) {
    Ddec6ChainIteration iteration;
    iteration.update_kappa = state.update_kappa;
    iteration.completed_stage = state.completed_stage;
    iteration.charges = state.charges;
    iteration.valence_population = state.population;
    iteration.renormalization = state.renormalization;
    iteration.normalization = state.normalization;
    result.iterations.push_back(std::move(iteration));
  }

  auto profile_bar = upstream_final_profiles;
  auto renormalization_bar = zeros(atom_count);
  for (std::size_t index = states.size(); index-- > 0;) {
    const auto &state = states[index];
    auto average_density_bar = zeros(atom_count, shell_count);
    auto average_slope_bar = zeros(atom_count);
    auto population_bar = zeros(atom_count);
    auto kappa_profile_bar = zeros(atom_count, shell_count);

    if (state.update_kappa) {
      const auto reverse = kappa_renormalization_vjp(
          state.profiles, state.renormalization, state.population,
          state.average.slope, charge_tolerance / 100.0, profile_bar,
          renormalization_bar);
      kappa_profile_bar = reverse.profile_gradient;
      population_bar = reverse.valence_population_gradient;
      average_slope_bar = reverse.slope_gradient;
      renormalization_bar = reverse.renormalization_gradient;
    } else {
      if (state.completed_stage < kFinalStage) {
        for (std::size_t atom = 0; atom < atom_count; ++atom) {
          const auto reverse = tail_exponential_reshape_vjp(
              state.average.density[atom], first_exp[atom], second_exp[atom],
              state.weights[atom], profile_bar[atom]);
          average_density_bar[atom] = reverse.density_gradient;
          for (std::size_t shell = 0; shell < shell_count; ++shell) {
            result.first_exp_gradient[atom][shell] +=
                reverse.first_exp_gradient[shell];
            result.second_exp_gradient[atom][shell] +=
                reverse.second_exp_gradient[shell];
          }
        }
        profile_bar = zeros(atom_count, shell_count);
      }
      if (state.completed_stage == kFinalStage) {
        population_bar.resize(atom_count);
        for (std::size_t atom = 0; atom < atom_count; ++atom)
          population_bar[atom] = -upstream_charges[atom];
      }
    }

    const auto average_reverse = weighted_spherical_average_vjp(
        collect_shell_statistics(state.partition.shells,
                                 &ShellStatistics::sum_density),
        collect_shell_statistics(state.partition.shells,
                                 &ShellStatistics::sum_weighted_density),
        collect_shell_statistics(state.partition.shells,
                                 &ShellStatistics::sum_weighted_points),
        collect_shell_points(state.partition.shells), grid.volume_element,
        average_density_bar, average_slope_bar);
    const Real raw_total = sum(state.raw_population);
    Real normalization_bar = 0.0;
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      normalization_bar += population_bar[atom] * state.raw_population[atom];
    }
    const Real eta = state.normalization;
    auto raw_population_bar = zeros(atom_count);
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      raw_population_bar[atom] =
          eta * population_bar[atom] -
          normalization_bar * valence_electrons / (raw_total * raw_total);
      result.core_population_gradient[atom] -= raw_population_bar[atom];
    }
    result.valence_electron_gradient += normalization_bar / raw_total;

    auto sum_density_bar = average_reverse.sum_density_gradient;
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        sum_density_bar[atom][shell] +=
            grid.volume_element * raw_population_bar[atom];
      }
    }
    const auto partition_reverse = partition_profiles_statistics_vjp(
        system, grid, geometry, state.profiles, 1.0, denominator_tolerance,
        zero_population, sum_density_bar,
        average_reverse.sum_weighted_density_gradient,
        average_reverse.sum_weighted_points_gradient);
    profile_bar = partition_reverse.profile_gradient;
    for (std::size_t atom = 0; atom < atom_count; ++atom) {
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        profile_bar[atom][shell] += kappa_profile_bar[atom][shell];
      }
    }
    if (!state.update_kappa && state.completed_stage == kFinalStage) {
      for (std::size_t atom = 0; atom < atom_count; ++atom) {
        for (std::size_t shell = 0; shell < shell_count; ++shell) {
          profile_bar[atom][shell] += upstream_final_profiles[atom][shell];
        }
      }
    }
    add_scaled(result.density_gradient, partition_reverse.density_gradient,
               1.0);
  }

  auto conditioned_density_bar = zeros(atom_count, shell_count);
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    conditioned_density_bar[atom] =
        monotonic_decay_reshape_qp_vjp(conditioned.density[atom], weights[atom],
                                       profile_bar[atom])
            .density_gradient;
  }
  const auto conditioning_reverse = condition_reference_density_vjp(
      collect_shell_statistics(initial_partition.shells,
                               &ShellStatistics::sum_density),
      shell_counts, grid.volume_element, system.Z, core_electrons,
      core_population, reference_charges, valence_electrons, charge_tolerance,
      conditioned_density_bar);
  result.reference_charge_gradient =
      conditioning_reverse.reference_charge_gradient;
  add_scaled(result.core_population_gradient,
             conditioning_reverse.core_population_gradient, 1.0);
  result.valence_electron_gradient +=
      conditioning_reverse.valence_electron_gradient;
  const auto initial_reverse = partition_profiles_statistics_vjp(
      system, grid, geometry, initial_profiles, 1.0, denominator_tolerance,
      zero_population, conditioning_reverse.shell_sum_gradient, zero_shells,
      zero_shells);
  result.initial_profile_gradient = initial_reverse.profile_gradient;
  add_scaled(result.density_gradient, initial_reverse.density_gradient, 1.0);
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    result.populations[atom] = static_cast<Real>(system.Z[atom]) -
                               static_cast<Real>(core_electrons[atom]) -
                               result.charges[atom];
  }
  return result;
}

} // namespace densityforge