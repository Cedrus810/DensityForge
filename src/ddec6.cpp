#include "densityforge/ddec6.hpp"

#include "densityforge/reference.hpp"
#include "densityforge/reshaping.hpp"
#include "densityforge/stockholder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace densityforge {
namespace {

constexpr Real kZeroTolerance = 1e-10;
constexpr Real kLocalizingPower = 4.0;
constexpr Real kMinimumBuriedTailExponent = 1.75;
constexpr Real kMaximumBuriedTailExponent = 2.5;
constexpr Real kMaxRenormalization = 10.0;

std::vector<Real> compute_denominator(const PartitionGeometry& geometry,
                                      const std::vector<std::vector<Real>>& profiles,
                                      std::size_t grid_size) {
  std::vector<Real> denominator(grid_size, 0.0);
  for (std::size_t atom = 0; atom < profiles.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      denominator[incidence.grid_index] += profiles[atom][incidence.shell];
    }
  }
  return denominator;
}

std::vector<Real> core_population_or_zero(const System& system) {
  if (system.core_population.size() == system.size()) {
    return system.core_population;
  }
  return std::vector<Real>(system.size(), 0.0);
}

std::vector<Real> core_electrons_or_zero(const System& system) {
  if (system.n_core.size() == system.size()) {
    std::vector<Real> result(system.size());
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      result[atom] = static_cast<Real>(system.n_core[atom]);
    }
    return result;
  }
  return std::vector<Real>(system.size(), 0.0);
}

Real sum(const std::vector<Real>& values) {
  Real result = 0.0;
  for (Real value : values) result += value;
  return result;
}

}  // namespace

Ddec6Result ddec6_partition(const System& system, const DensityGrid& input_grid,
                            const ReferenceLibrary& reference,
                            const Ddec6Options& options) {
  using Clock = std::chrono::steady_clock;
  const auto total_start = Clock::now();
  system.validate();
  input_grid.validate();
  if (system.size() == 0) {
    throw Error("DDEC6 requires at least one atom");
  }
  if (options.max_iterations < 7) {
    throw Error("DDEC6 max_iterations must allow all seven stages");
  }
  if (!std::isfinite(options.charge_tolerance) || options.charge_tolerance <= 0.0) {
    throw Error("DDEC6 charge_tolerance must be positive and finite");
  }

  const auto core_population = core_population_or_zero(system);
  const auto core_electrons = core_electrons_or_zero(system);
  Real nvalence = -system.total_charge;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    nvalence += static_cast<Real>(system.Z[atom]) - core_electrons[atom];
  }
  if (!(nvalence > 0.0)) {
    throw Error("DDEC6 requires a positive valence-electron count");
  }

  Real negative_density_integral = 0.0;
  std::size_t negative_density_points = 0;
  const auto recorded_negative_integral =
      input_grid.metadata.find("input_negative_density_integral");
  const auto recorded_negative_points =
      input_grid.metadata.find("clamped_negative_density_points");
  if (recorded_negative_integral != input_grid.metadata.end()) {
    negative_density_integral = std::stod(recorded_negative_integral->second);
  }
  if (recorded_negative_points != input_grid.metadata.end()) {
    negative_density_points = static_cast<std::size_t>(
        std::stoull(recorded_negative_points->second));
  }
  std::size_t current_negative_points = 0;
  for (Real value : input_grid.rho) {
    if (value < 0.0) {
      negative_density_integral += value * input_grid.volume_element;
      ++negative_density_points;
      ++current_negative_points;
    }
  }
  std::optional<DensityGrid> nonnegative_grid;
  if (current_negative_points > 0) {
    nonnegative_grid.emplace(input_grid);
    for (Real& value : nonnegative_grid->rho) {
      value = std::max(value, 0.0);
    }
  }
  const DensityGrid& grid = nonnegative_grid ? *nonnegative_grid : input_grid;

  std::vector<std::vector<Real>> profiles;
  profiles.reserve(system.size());
  Real cutoff_bohr = 0.0;
  std::size_t nshells = 0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    const auto& neutral = reference.at(system.Z[atom], 0);
    if (atom == 0) {
      cutoff_bohr = neutral.cutoff_bohr;
      nshells = neutral.shell_density.size();
    } else if (neutral.shell_density.size() != nshells ||
               std::abs(neutral.cutoff_bohr - cutoff_bohr) > kZeroTolerance) {
      throw Error("DDEC6 requires a common reference radial grid");
    }
    profiles.push_back(reference_density_for_charge(reference, system.Z[atom], 0.0));
  }

  const auto geometry = build_partition_geometry(system, grid, cutoff_bohr, nshells);
  const auto geometry_end = Clock::now();
  Ddec6Result result;
  CudaPartitionWorkspacePtr cuda_workspace;
  if (options.backend == ExecutionBackend::Cuda) {
    cuda_workspace = create_cuda_partition_workspace(system, grid, geometry, nshells);
  }
  auto partition = [&](const std::vector<std::vector<Real>>& current_profiles,
                       Real localized_power, Real denominator_tolerance,
                       bool compute_shells) {
    ProfilePartitionResult partitioned;
    if (options.backend == ExecutionBackend::Cuda) {
      partitioned = partition_profiles_cuda(system, grid, geometry, current_profiles,
                                            localized_power, denominator_tolerance,
                                            compute_shells, false, cuda_workspace);
      result.partition.diagnostics["cuda_partition_calls"] += 1.0;
      for (const char* key : {"cuda_denominator_seconds", "cuda_accumulate_seconds",
                              "cuda_fraction_sum_seconds", "cuda_population_seconds"}) {
        result.partition.diagnostics[std::string(key) + "_total"] +=
            partitioned.diagnostics.at(key);
      }
    } else {
      partitioned = partition_profiles(system, grid, geometry, current_profiles,
                                       localized_power, denominator_tolerance,
                                       compute_shells, false);
    }
    return partitioned;
  };

  std::vector<Real> reference_charges(system.size(), 0.0);
  std::vector<Real> stockholder_charges;
  std::vector<Real> localized_charges;

  for (int stage = 1; stage <= 2; ++stage) {
    auto ordinary = partition(profiles, 1.0, kZeroTolerance, false);
    auto localized = partition(profiles, kLocalizingPower, 0.0, false);
    std::vector<Real> valence_population(system.size());
    std::vector<Real> localized_population(system.size());
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      valence_population[atom] = ordinary.populations[atom] - core_population[atom];
      localized_population[atom] = localized.populations[atom] - core_electrons[atom];
    }
    const Real normalization = nvalence / sum(valence_population);
    if (!std::isfinite(normalization)) {
      throw Error("invalid DDEC6 stage normalization");
    }
    stockholder_charges.resize(system.size());
    localized_charges.resize(system.size());
    reference_charges.resize(system.size());
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      valence_population[atom] *= normalization;
      localized_population[atom] *= normalization;
      stockholder_charges[atom] = static_cast<Real>(system.Z[atom]) -
                                  core_electrons[atom] - valence_population[atom];
      localized_charges[atom] = static_cast<Real>(system.Z[atom]) -
                                core_electrons[atom] - localized_population[atom];
      reference_charges[atom] =
          (2.0 * localized_charges[atom] + stockholder_charges[atom]) / 3.0;
    }
    if (stage == 1) {
      result.hirshfeld_charges = stockholder_charges;
      result.reference_charges_stage1 = reference_charges;
    } else {
      result.reference_charges_stage2 = reference_charges;
    }
    Ddec6StageTrace trace;
    trace.iteration = stage;
    trace.charges = stockholder_charges;
    trace.reference_charges = reference_charges;
    trace.diagnostics["normalization"] = normalization;
    trace.diagnostics["uncovered_density_integral"] =
        ordinary.diagnostics["uncovered_density_integral"];
    result.stage_traces.push_back(std::move(trace));
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      profiles[atom] = reference_density_for_charge(reference, system.Z[atom],
                                                    reference_charges[atom]);
    }
  }
  const auto stage12_end = Clock::now();

  auto conditioned = partition(profiles, 1.0, kZeroTolerance * kZeroTolerance, true);
  std::vector<std::vector<Real>> sigma(system.size(),
                                       std::vector<Real>(nshells, 0.0));
  std::vector<Real> conditioned_population(system.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (std::size_t shell = 0; shell < nshells; ++shell) {
      const auto& stats = conditioned.shells[atom];
      if (stats.sum_points[shell] > 0) {
        sigma[atom][shell] = stats.sum_density[shell] /
                             static_cast<Real>(stats.sum_points[shell]);
      }
      conditioned_population[atom] += stats.sum_density[shell] * grid.volume_element;
    }
  }
  Real conditioned_valence = 0.0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    conditioned_valence += conditioned_population[atom] - core_population[atom];
  }
  const Real conditioning_normalization = nvalence / conditioned_valence;
  if (!std::isfinite(conditioning_normalization)) {
    throw Error("invalid DDEC6 conditioning normalization");
  }
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    const Real target = (static_cast<Real>(system.Z[atom]) - core_electrons[atom] -
                         reference_charges[atom]) /
                            conditioning_normalization +
                        core_population[atom];
    if (conditioned_population[atom] > options.charge_tolerance) {
      const Real scale = target / conditioned_population[atom];
      for (Real& value : sigma[atom]) {
        value = std::max(value * scale, 0.0);
      }
    }
  }

  std::vector<std::vector<Real>> partial_density(system.size());
  int max_reshaping_iterations = 1;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    std::vector<Real> weight(nshells);
    for (std::size_t shell = 0; shell < nshells; ++shell) {
      weight[shell] = static_cast<Real>(conditioned.shells[atom].sum_points[shell]) *
                      grid.volume_element;
    }
    auto reshaped = options.monotonic_reshape_mode == MonotonicReshapeMode::ExactQp
                        ? monotonic_decay_reshape_qp(sigma[atom], weight)
                        : monotonic_decay_reshape(sigma[atom], weight);
    partial_density[atom] = std::move(reshaped.density);
    max_reshaping_iterations = std::max(max_reshaping_iterations, reshaped.iterations);
  }

  const auto conditioned_denominator =
      compute_denominator(geometry, partial_density, grid.size());
  std::vector<std::vector<Real>> sum_sqrt(system.size(),
                                          std::vector<Real>(nshells, 0.0));
  std::vector<std::vector<Real>> sum_over_sqrt(system.size(),
                                               std::vector<Real>(nshells, 0.0));
  std::vector<std::vector<std::size_t>> tau_points(
      system.size(), std::vector<std::size_t>(nshells, 0));
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      const Real denom = conditioned_denominator[incidence.grid_index];
      if (denom > kZeroTolerance * kZeroTolerance) {
        const Real root = std::sqrt(denom);
        sum_sqrt[atom][incidence.shell] += root;
        sum_over_sqrt[atom][incidence.shell] +=
            partial_density[atom][incidence.shell] / root;
        tau_points[atom][incidence.shell] += 1;
      }
    }
  }

  const Real scalefactor = static_cast<Real>(nshells) / cutoff_bohr;
  std::vector<std::vector<Real>> first_exp(system.size(),
                                           std::vector<Real>(nshells, 0.0));
  std::vector<std::vector<Real>> second_exp(system.size(),
                                            std::vector<Real>(nshells, 0.0));
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (std::size_t shell = 0; shell < nshells; ++shell) {
      const Real tau = tau_points[atom][shell] > 0
                           ? sum_over_sqrt[atom][shell] / sum_sqrt[atom][shell]
                           : 1.0;
      const Real one_minus_tau2 = 1.0 - tau * tau;
      first_exp[atom][shell] =
          std::exp(-kMinimumBuriedTailExponent * one_minus_tau2 / scalefactor);
      const Real second_term = one_minus_tau2 / kMaximumBuriedTailExponent;
      second_exp[atom][shell] = second_term > 0.01
                                    ? std::exp(-1.0 / (scalefactor * second_term))
                                    : 0.0;
    }
  }

  Ddec6StageTrace stage3;
  stage3.iteration = 3;
  stage3.reference_charges = reference_charges;
  stage3.diagnostics["conditioning_normalization"] = conditioning_normalization;
  stage3.diagnostics["reshaping_iterations"] =
      static_cast<Real>(max_reshaping_iterations);
  result.stage_traces.push_back(std::move(stage3));
  const auto conditioning_end = Clock::now();

  int completed_steps = 3;
  bool update_kappa = false;
  int kappa_updates = 0;
  int valence_iterations = 0;
  Real minimum_valence_population = std::numeric_limits<Real>::infinity();
  std::vector<Real> renormalization(system.size(), 1.0);
  std::vector<Real> old_charges = stockholder_charges;
  Real old_change = 0.0;
  std::vector<std::vector<Real>> weighted_average(system.size(),
                                     std::vector<Real>(nshells, 0.0));
  result.partition.charges = stockholder_charges;

  for (int iteration = 4; iteration <= options.max_iterations; ++iteration) {
    ++valence_iterations;
    auto current = partition(partial_density, 1.0, kZeroTolerance, true);
    std::vector<Real> slope(system.size(), 0.0);
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      const auto& stats = current.shells[atom];
      for (std::size_t shell = 0; shell < nshells; ++shell) {
        if (stats.sum_points[shell] > 0) {
          const Real spherical = stats.sum_density[shell] /
                                 static_cast<Real>(stats.sum_points[shell]);
          weighted_average[atom][shell] =
              (stats.sum_density[shell] - stats.sum_weighted_density[shell] +
               0.2 * stats.sum_weighted_points[shell] * spherical) /
              (static_cast<Real>(stats.sum_points[shell]) -
               0.8 * stats.sum_weighted_points[shell]);
          slope[atom] += (stats.sum_density[shell] -
                          stats.sum_weighted_density[shell]) *
                         grid.volume_element;
        } else {
          weighted_average[atom][shell] = 0.0;
        }
      }
    }

    std::vector<Real> valence_population(system.size());
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      Real population = 0.0;
      for (std::size_t shell = 0; shell < nshells; ++shell) {
        population += current.shells[atom].sum_density[shell] * grid.volume_element;
      }
      valence_population[atom] = population - core_population[atom];
    }
    const Real normalization = nvalence / sum(valence_population);
    if (!std::isfinite(normalization)) {
      throw Error("invalid DDEC6 iteration normalization");
    }
    std::vector<Real> charges(system.size());
    Real max_change = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      valence_population[atom] *= normalization;
      minimum_valence_population =
          std::min(minimum_valence_population, valence_population[atom]);
      charges[atom] = static_cast<Real>(system.Z[atom]) - core_electrons[atom] -
                      valence_population[atom];
      max_change = std::max(max_change, std::abs(charges[atom] - old_charges[atom]));
    }

    if (iteration == 4) {
      update_kappa = false;
    } else {
      for (Real population : valence_population) {
        if (population < -options.charge_tolerance) {
          update_kappa = true;
        }
      }
      if (update_kappa &&
          std::max(max_change, old_change) < options.charge_tolerance) {
        update_kappa = false;
        std::fill(renormalization.begin(), renormalization.end(), 1.0);
      }
    }

    Ddec6StageTrace trace;
    trace.iteration = iteration;
    trace.charges = charges;
    trace.reference_charges = reference_charges;
    trace.diagnostics["normalization"] = normalization;
    trace.diagnostics["max_charge_change"] = max_change;
    trace.diagnostics["update_kappa"] = update_kappa ? 1.0 : 0.0;
    trace.diagnostics["minimum_valence_population"] =
        *std::min_element(valence_population.begin(), valence_population.end());
    trace.diagnostics["completed_steps"] = static_cast<Real>(completed_steps);
    trace.diagnostics["uncovered_density_integral"] =
        current.diagnostics["uncovered_density_integral"];

    if (update_kappa) {
      ++kappa_updates;
      const Real nonoverlapping_tolerance =
          options.charge_tolerance / (10.0 * kMaxRenormalization);
      for (std::size_t atom = 0; atom < system.size(); ++atom) {
        for (Real& value : partial_density[atom]) {
          value /= renormalization[atom];
        }
        if (slope[atom] > nonoverlapping_tolerance) {
          renormalization[atom] = std::max(
              1.0, renormalization[atom] *
                        std::exp(-valence_population[atom] / slope[atom]));
        } else {
          renormalization[atom] = 1.0;
        }
        for (Real& value : partial_density[atom]) {
          value *= renormalization[atom];
        }
      }
      result.stage_traces.push_back(std::move(trace));
    } else {
      ++completed_steps;
      trace.diagnostics["completed_steps"] = static_cast<Real>(completed_steps);
      result.stage_traces.push_back(std::move(trace));
      result.partition.charges = charges;
      result.partition.populations.assign(system.size(), 0.0);
      for (std::size_t atom = 0; atom < system.size(); ++atom) {
        result.partition.populations[atom] =
            static_cast<Real>(system.Z[atom]) - core_electrons[atom] - charges[atom];
      }
      if (completed_steps == 7) {
        break;
      }
      partial_density = weighted_average;
      for (std::size_t atom = 0; atom < system.size(); ++atom) {
        std::vector<Real> weight(nshells);
        for (std::size_t shell = 0; shell < nshells; ++shell) {
          weight[shell] = static_cast<Real>(current.shells[atom].sum_points[shell]) *
                          grid.volume_element;
        }
        auto reshaped = tail_exponential_reshape(weighted_average[atom],
                                                 first_exp[atom], second_exp[atom],
                                                 weight);
        partial_density[atom] = std::move(reshaped.density);
      }
    }
    old_charges = charges;
    old_change = max_change;
  }
  const auto iteration_end = Clock::now();

  result.final_profiles = partial_density;
  result.partition.radial_density = options.compute_radial
                                        ? std::move(weighted_average)
                                        : std::vector<std::vector<Real>>{};
  result.partition.diagnostics["nvalence"] = nvalence;
  result.partition.diagnostics["core_electrons"] = sum(core_electrons);
  result.partition.diagnostics["integrated_electrons"] = grid.integrate();
  result.partition.diagnostics["stage1_reference_charge_sum"] =
      sum(result.reference_charges_stage1);
  result.partition.diagnostics["stage2_reference_charge_sum"] =
      sum(result.reference_charges_stage2);
  result.partition.diagnostics["completed_steps"] =
      static_cast<Real>(completed_steps);
  result.partition.diagnostics["converged"] = completed_steps == 7 ? 1.0 : 0.0;
  result.partition.diagnostics["charge_sum"] = sum(result.partition.charges);
  result.partition.diagnostics["valence_population_sum"] =
      sum(result.partition.populations);
  result.partition.diagnostics["valence_iterations"] =
      static_cast<Real>(valence_iterations);
  result.partition.diagnostics["kappa_updates"] = static_cast<Real>(kappa_updates);
  result.partition.diagnostics["minimum_valence_population"] =
      minimum_valence_population;
  result.partition.diagnostics["input_negative_density_integral"] =
      negative_density_integral;
  result.partition.diagnostics["clamped_negative_density_points"] =
      static_cast<Real>(negative_density_points);
  result.partition.provenance["algorithm"] = "ddec6";
  result.partition.provenance["reference_digest"] = reference.source_digest;
  result.partition.provenance["precision"] = "float64";
  result.partition.provenance["profile"] = "chargemol_3_5_exact_candidate";
  result.partition.provenance["monotonic_reshape"] =
      options.monotonic_reshape_mode == MonotonicReshapeMode::ExactQp
          ? "exact_qp"
          : "chargemol_compatible";
  result.partition.diagnostics["monotonic_reshape_qp"] =
      options.monotonic_reshape_mode == MonotonicReshapeMode::ExactQp ? 1.0 : 0.0;
  auto seconds = [](Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<Real>(end - begin).count();
  };
  result.partition.diagnostics["geometry_seconds"] = seconds(total_start, geometry_end);
  result.partition.diagnostics["stage1_2_seconds"] = seconds(geometry_end, stage12_end);
  result.partition.diagnostics["conditioning_seconds"] =
      seconds(stage12_end, conditioning_end);
  result.partition.diagnostics["iteration_seconds"] =
      seconds(conditioning_end, iteration_end);
  result.partition.diagnostics["total_seconds"] = seconds(total_start, iteration_end);
  return result;
}

}  // namespace densityforge
