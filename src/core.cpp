#include "densityforge/reference.hpp"

#include "densityforge/geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace densityforge {
namespace {

constexpr Real kZeroTolerance = 1e-10;
constexpr Real kChargeConvergenceTolerance = 1e-5;
constexpr Real kMaxCoreElectronsPerPixel = 30.0;

struct CoreContribution {
  std::size_t index = 0;
  std::size_t shell = 0;
};

Real inverse_column_norm(const Mat3& inverse, std::size_t axis) {
  Real squared = 0.0;
  for (std::size_t row = 0; row < 3; ++row) {
    squared += inverse[row][axis] * inverse[row][axis];
  }
  return std::sqrt(squared);
}

std::vector<std::vector<CoreContribution>> build_core_contributions(
    const System& system, const DensityGrid& grid,
    const ReferenceLibrary& reference) {
  const auto inverse_grid = inverse(grid.grid_vectors);
  if (!inverse_grid) throw Error("core grid vectors are singular");
  const bool periodic = system.pbc[0] || system.pbc[1] || system.pbc[2];
  std::optional<Mat3> inverse_cell;
  if (periodic) {
    inverse_cell = inverse(*system.cell);
    if (!inverse_cell) throw Error("periodic cell is singular");
  }
  Vec3 fractional_min{};
  Vec3 fractional_max{};
  if (periodic) {
    bool first = true;
    for (int mask = 0; mask < 8; ++mask) {
      Vec3 corner = grid.origin;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if ((mask >> axis) & 1) {
          corner = add(corner, scale(grid.grid_vectors[axis],
                                     static_cast<Real>(grid.shape[axis] - 1)));
        }
      }
      const Vec3 fractional = row_times_matrix(corner, *inverse_cell);
      if (first) {
        fractional_min = fractional;
        fractional_max = fractional;
        first = false;
      } else {
        for (std::size_t axis = 0; axis < 3; ++axis) {
          fractional_min[axis] = std::min(fractional_min[axis], fractional[axis]);
          fractional_max[axis] = std::max(fractional_max[axis], fractional[axis]);
        }
      }
    }
  }

  struct Candidate {
    std::size_t index = 0;
    std::size_t shell = 0;
    std::array<int, 3> image{0, 0, 0};
  };
  std::vector<std::vector<CoreContribution>> contributions(system.size());
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (system.n_core.empty() || system.n_core[atom] == 0) continue;
    const auto& profile = reference.core_profiles.at({system.Z[atom], system.n_core[atom]});
    auto build_bruteforce = [&]() {
      std::vector<Vec3> shifts;
      for (std::size_t i = 0; i < grid.shape[0]; ++i) {
        for (std::size_t j = 0; j < grid.shape[1]; ++j) {
          for (std::size_t k = 0; k < grid.shape[2]; ++k) {
            const std::size_t index =
                (i * grid.shape[1] + j) * grid.shape[2] + k;
            const Vec3 point = grid.point(i, j, k);
            periodic_image_shifts(system, point, system.R[atom], profile.cutoff_bohr,
                                  shifts);
            for (const Vec3& shift : shifts) {
              const Real radius = norm(sub(sub(point, system.R[atom]), shift));
              const Real scaled = radius / profile.shell_width() + kZeroTolerance;
              const std::size_t shell = static_cast<std::size_t>(std::ceil(scaled));
              if (shell > 0 && shell <= profile.shell_density.size()) {
                contributions[atom].push_back({index, shell - 1});
              }
            }
          }
        }
      }
    };
    std::array<long long, 3> shift_lower{0, 0, 0};
    std::array<long long, 3> shift_upper{0, 0, 0};
    if (periodic) {
      const Vec3 atom_fractional = row_times_matrix(system.R[atom], *inverse_cell);
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!system.pbc[axis]) continue;
        const Real bound = profile.cutoff_bohr * inverse_column_norm(*inverse_cell, axis);
        shift_lower[axis] = static_cast<long long>(std::ceil(
            fractional_min[axis] - bound - atom_fractional[axis] - 1e-12));
        shift_upper[axis] = static_cast<long long>(std::floor(
            fractional_max[axis] + bound - atom_fractional[axis] + 1e-12));
      }
    }
    struct ImageBounds {
      std::array<int, 3> image{0, 0, 0};
      Vec3 center{};
      std::array<long long, 3> lower{};
      std::array<long long, 3> upper{};
    };
    std::vector<ImageBounds> image_bounds;
    std::size_t estimated_points = 0;
    for (long long n0 = shift_lower[0]; n0 <= shift_upper[0]; ++n0) {
      for (long long n1 = shift_lower[1]; n1 <= shift_upper[1]; ++n1) {
        for (long long n2 = shift_lower[2]; n2 <= shift_upper[2]; ++n2) {
          const std::array<int, 3> image{static_cast<int>(n0), static_cast<int>(n1),
                                         static_cast<int>(n2)};
          const Vec3 shift = periodic
                                 ? add(scale((*system.cell)[0], static_cast<Real>(n0)),
                                       add(scale((*system.cell)[1], static_cast<Real>(n1)),
                                           scale((*system.cell)[2], static_cast<Real>(n2))))
                                 : Vec3{0.0, 0.0, 0.0};
          const Vec3 center = add(system.R[atom], shift);
          const Vec3 center_fractional =
              row_times_matrix(sub(center, grid.origin), *inverse_grid);
          std::array<long long, 3> lower{};
          std::array<long long, 3> upper{};
          for (std::size_t axis = 0; axis < 3; ++axis) {
            const Real bound = profile.cutoff_bohr * inverse_column_norm(*inverse_grid, axis);
            lower[axis] = std::max<long long>(
                0, static_cast<long long>(std::ceil(center_fractional[axis] - bound - 1e-12)));
            upper[axis] = std::min<long long>(
                static_cast<long long>(grid.shape[axis]) - 1,
                static_cast<long long>(std::floor(center_fractional[axis] + bound + 1e-12)));
          }
          image_bounds.push_back(ImageBounds{image, center, lower, upper});
          std::size_t image_points = 1;
          for (std::size_t axis = 0; axis < 3; ++axis) {
            const long long span = upper[axis] - lower[axis] + 1;
            if (span <= 0) {
              image_points = 0;
              break;
            }
            const auto count = static_cast<std::size_t>(span);
            if (image_points > grid.size() / count) {
              image_points = grid.size() + 1;
              break;
            }
            image_points *= count;
          }
          if (estimated_points <= grid.size()) {
            if (image_points > grid.size() - estimated_points) {
              estimated_points = grid.size() + 1;
            } else {
              estimated_points += image_points;
            }
          }
        }
      }
    }
    if (estimated_points > grid.size() * 3 / 4) {
      build_bruteforce();
      continue;
    }

    std::vector<Candidate> candidates;
    for (const auto& bounds : image_bounds) {
      const auto& image = bounds.image;
      const auto& center = bounds.center;
      const auto& lower = bounds.lower;
      const auto& upper = bounds.upper;
      for (long long i = lower[0]; i <= upper[0]; ++i) {
        for (long long j = lower[1]; j <= upper[1]; ++j) {
          for (long long k = lower[2]; k <= upper[2]; ++k) {
            const std::size_t index =
                (static_cast<std::size_t>(i) * grid.shape[1] +
                 static_cast<std::size_t>(j)) *
                    grid.shape[2] +
                static_cast<std::size_t>(k);
            const Vec3 point = grid.point(static_cast<std::size_t>(i),
                                          static_cast<std::size_t>(j),
                                          static_cast<std::size_t>(k));
            const Real radius = norm(sub(point, center));
            if (radius >= profile.cutoff_bohr) continue;
            const Real scaled = radius / profile.shell_width() + kZeroTolerance;
            const std::size_t shell = static_cast<std::size_t>(std::ceil(scaled));
            if (shell > 0 && shell <= profile.shell_density.size()) {
              candidates.push_back(Candidate{index, shell - 1, image});
            }
          }
        }
      }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& left, const Candidate& right) {
                if (left.index != right.index) return left.index < right.index;
                return left.image < right.image;
              });
    auto& output = contributions[atom];
    output.reserve(candidates.size());
    for (const auto& candidate : candidates) {
      output.push_back({candidate.index, candidate.shell});
    }
  }
  return contributions;
}

void recompute_pseudodensity(
    const std::vector<std::vector<CoreContribution>>& contributions,
    const std::vector<std::vector<Real>>& partial_density,
    std::vector<Real>& pseudodensity) {
  std::fill(pseudodensity.begin(), pseudodensity.end(), 0.0);
  for (std::size_t atom = 0; atom < contributions.size(); ++atom) {
    for (const auto& contribution : contributions[atom]) {
      pseudodensity[contribution.index] += partial_density[atom][contribution.shell];
    }
  }
}

void accumulate_statistics(
    const std::vector<std::vector<CoreContribution>>& contributions,
    const std::vector<std::vector<Real>>& partial_density,
    const std::vector<Real>& pseudodensity,
    const std::vector<Real>& core_density, Real volume_element,
    std::vector<std::vector<Real>>& summed_density,
    std::vector<std::vector<std::size_t>>& summed_points,
    std::vector<Real>& population) {
  for (auto& atom_sums : summed_density) {
    std::fill(atom_sums.begin(), atom_sums.end(), 0.0);
  }
  for (auto& atom_counts : summed_points) {
    std::fill(atom_counts.begin(), atom_counts.end(), 0);
  }
  for (std::size_t atom = 0; atom < contributions.size(); ++atom) {
    for (const auto& contribution : contributions[atom]) {
      if (pseudodensity[contribution.index] > kZeroTolerance) {
        const Real local = partial_density[atom][contribution.shell] *
                           core_density[contribution.index] /
                           pseudodensity[contribution.index];
        summed_density[atom][contribution.shell] += local;
        summed_points[atom][contribution.shell] += 1;
      }
    }
  }
  for (std::size_t atom = 0; atom < population.size(); ++atom) {
    Real total = 0.0;
    for (Real value : summed_density[atom]) {
      total += value;
    }
    population[atom] = total * volume_element;
  }
}

void update_partial_density(std::vector<std::vector<Real>>& partial_density,
                            const std::vector<std::vector<Real>>& summed_density,
                            const std::vector<std::vector<std::size_t>>& summed_points,
                            Real shell_width) {
  const Real decay = std::exp(-2.0 * shell_width);
  for (std::size_t atom = 0; atom < partial_density.size(); ++atom) {
    if (partial_density[atom].empty()) {
      continue;
    }
    partial_density[atom][0] = summed_points[atom][0] > 0
                                   ? summed_density[atom][0] /
                                         static_cast<Real>(summed_points[atom][0])
                                   : 0.0;
    Real previous = partial_density[atom][0];
    for (std::size_t shell = 1; shell < partial_density[atom].size(); ++shell) {
      const Real average = summed_points[atom][shell] > 0
                               ? summed_density[atom][shell] /
                                     static_cast<Real>(summed_points[atom][shell])
                               : 0.0;
      if (summed_points[atom][shell] > 0 && previous > 0.0) {
        partial_density[atom][shell] =
            std::max(std::min(average, previous * decay), 0.0);
      } else {
        partial_density[atom][shell] = std::max(average, 0.0);
      }
      previous = partial_density[atom][shell];
    }
  }
}

}  // namespace

CoreReconstructionResult reconstruct_core_density(System& system, DensityGrid& grid,
                                                   const ReferenceLibrary& reference) {
  system.validate();
  grid.validate();
  if (system.density_kind != DensityKind::PseudoValence) {
    throw Error("core reconstruction requires a pseudo-valence input density");
  }
  if (system.n_core.size() != system.size()) {
    throw Error("core reconstruction requires one core-electron count per atom");
  }

  Real negative_density_integral = 0.0;
  std::size_t negative_density_points = 0;
  for (Real value : grid.rho) {
    if (value < 0.0) {
      negative_density_integral += value * grid.volume_element;
      ++negative_density_points;
    }
  }
  for (Real& value : grid.rho) {
    value = std::max(value, 0.0);
  }
  std::ostringstream negative_integral_text;
  negative_integral_text << std::setprecision(17) << negative_density_integral;
  grid.metadata["input_negative_density_integral"] = negative_integral_text.str();
  grid.metadata["clamped_negative_density_points"] =
      std::to_string(negative_density_points);

  std::size_t nshells = 0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (system.n_core[atom] > 0) {
      const auto it = reference.core_profiles.find({system.Z[atom], system.n_core[atom]});
      if (it == reference.core_profiles.end()) {
        throw Error("missing core reference profile for Z=" +
                    std::to_string(system.Z[atom]) + " core=" +
                    std::to_string(system.n_core[atom]));
      }
      if (nshells == 0) {
        nshells = it->second.shell_density.size();
      } else if (nshells != it->second.shell_density.size()) {
        throw Error("inconsistent core reference shell counts");
      }
    }
  }
  if (nshells == 0) {
    throw Error("core reconstruction requested but no atom has core electrons");
  }

  auto contributions = build_core_contributions(system, grid, reference);
  std::vector<Real> core_density(grid.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (system.n_core[atom] == 0) continue;
    const auto& profile = reference.core_profiles.at({system.Z[atom], system.n_core[atom]});
    for (const auto& contribution : contributions[atom]) {
      core_density[contribution.index] += profile.shell_density[contribution.shell];
    }
  }

  const Real density_cap = kMaxCoreElectronsPerPixel / grid.volume_element;
  for (Real& value : core_density) {
    value = std::min(value, density_cap);
  }

  std::vector<std::vector<Real>> partial_density(system.size());
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (system.n_core[atom] > 0) {
      partial_density[atom] = reference.at(system.Z[atom], 0).shell_density;
    }
  }

  std::vector<Real> pseudodensity(grid.size(), 0.0);
  std::vector<std::vector<Real>> summed_density(
      system.size(), std::vector<Real>(nshells, 0.0));
  std::vector<std::vector<std::size_t>> summed_points(
      system.size(), std::vector<std::size_t>(nshells, 0));
  std::vector<Real> population(system.size(), 0.0);
  std::vector<Real> old_population(system.size(), 0.0);
  const Real shell_width = reference.core_profiles.begin()->second.shell_width();

  for (int iteration = 1; iteration <= 200; ++iteration) {
    recompute_pseudodensity(contributions, partial_density, pseudodensity);
    accumulate_statistics(contributions, partial_density, pseudodensity, core_density,
                          grid.volume_element, summed_density, summed_points, population);
    Real change = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      change = std::max(change, std::abs(population[atom] - old_population[atom]));
    }
    old_population = population;
    if (change < kChargeConvergenceTolerance && iteration > 5) {
      break;
    }
    update_partial_density(partial_density, summed_density, summed_points, shell_width);
  }

  std::vector<Real> correction(system.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    correction[atom] = static_cast<Real>(system.n_core[atom]) - population[atom];
  }
  for (int iteration = 1; iteration <= 40; ++iteration) {
    std::vector<Real> sum_cubes(system.size(), 0.0);
    std::vector<Real> max_density(system.size(), 0.0);
    for (std::size_t atom = 0; atom < contributions.size(); ++atom) {
      for (const auto& contribution : contributions[atom]) {
        if (pseudodensity[contribution.index] > kZeroTolerance) {
          const Real local = partial_density[atom][contribution.shell] *
                             core_density[contribution.index] /
                             pseudodensity[contribution.index];
          sum_cubes[atom] += local * local * local;
          max_density[atom] = std::max(max_density[atom], local);
        }
      }
    }
    std::vector<Real> factor(system.size(), 0.0);
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      if (sum_cubes[atom] > kZeroTolerance * kZeroTolerance * kZeroTolerance &&
          max_density[atom] > kZeroTolerance) {
        factor[atom] = correction[atom] / (sum_cubes[atom] * grid.volume_element);
        factor[atom] = std::min(factor[atom],
                                0.25 / (max_density[atom] * max_density[atom]));
      }
    }

    std::vector<Real> corrected_density(grid.size(), 0.0);
    for (std::size_t atom = 0; atom < contributions.size(); ++atom) {
      for (const auto& contribution : contributions[atom]) {
        if (pseudodensity[contribution.index] > kZeroTolerance) {
          const Real local = partial_density[atom][contribution.shell] *
                             core_density[contribution.index] /
                             pseudodensity[contribution.index];
          if (local > kZeroTolerance * kZeroTolerance) {
            corrected_density[contribution.index] +=
                local / std::sqrt(1.0 - 2.0 * factor[atom] * local * local);
          }
        }
      }
    }
    core_density = std::move(corrected_density);
    accumulate_statistics(contributions, partial_density, pseudodensity, core_density,
                          grid.volume_element, summed_density, summed_points, population);

    Real max_correction = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      correction[atom] = static_cast<Real>(system.n_core[atom]) - population[atom];
      max_correction = std::max(max_correction, std::abs(correction[atom]));
    }
    if (max_correction < kChargeConvergenceTolerance) {
      break;
    }
    update_partial_density(partial_density, summed_density, summed_points, shell_width);
    recompute_pseudodensity(contributions, partial_density, pseudodensity);
  }

  CoreReconstructionResult result;
  result.added_electrons_per_atom = population;
  for (std::size_t index = 0; index < grid.rho.size(); ++index) {
    grid.rho[index] += core_density[index];
    result.added_electrons += core_density[index] * grid.volume_element;
  }
  system.density_kind = DensityKind::Reconstructed;
  system.core_population = result.added_electrons_per_atom;
  grid.representation = "reconstructed-all-electron";
  grid.metadata["core_reconstruction_added_electrons"] =
      std::to_string(result.added_electrons);
  system.provenance["core_reconstruction"] = "chargemol-core-reference";
  return result;
}

CoreReconstructionResult correct_core_density(
    System& system, DensityGrid& grid, const ReferenceLibrary& reference,
    std::vector<Real>& core_density,
    const std::vector<Real>& target_core_electrons) {
  system.validate();
  grid.validate();
  if (system.density_kind != DensityKind::PseudoValence &&
      system.density_kind != DensityKind::AllElectron &&
      system.density_kind != DensityKind::Reconstructed) {
    throw Error("invalid density kind for core correction");
  }
  if (core_density.size() != grid.size() ||
      target_core_electrons.size() != system.size()) {
    throw Error("core correction array size mismatch");
  }

  std::size_t nshells = 0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (system.n_core.empty() || system.n_core[atom] <= 0) continue;
    const auto it = reference.core_profiles.find({system.Z[atom], system.n_core[atom]});
    if (it == reference.core_profiles.end()) {
      throw Error("missing core reference profile for Z=" +
                  std::to_string(system.Z[atom]) + " core=" +
                  std::to_string(system.n_core[atom]));
    }
    if (nshells == 0) {
      nshells = it->second.shell_density.size();
    } else if (nshells != it->second.shell_density.size()) {
      throw Error("inconsistent core reference shell counts");
    }
  }
  if (nshells == 0) throw Error("core correction requires core reference profiles");

  auto contributions = build_core_contributions(system, grid, reference);

  const Real density_cap = kMaxCoreElectronsPerPixel / grid.volume_element;
  for (Real& value : core_density) value = std::min(value, density_cap);

  std::vector<std::vector<Real>> partial_density(system.size());
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    if (!system.n_core.empty() && system.n_core[atom] > 0) {
      partial_density[atom] = reference.at(system.Z[atom], 0).shell_density;
    }
  }
  std::vector<Real> pseudodensity(grid.size(), 0.0);
  std::vector<std::vector<Real>> summed_density(
      system.size(), std::vector<Real>(nshells, 0.0));
  std::vector<std::vector<std::size_t>> summed_points(
      system.size(), std::vector<std::size_t>(nshells, 0));
  std::vector<Real> population(system.size(), 0.0);
  std::vector<Real> old_population(system.size(), 0.0);
  const Real shell_width = reference.core_profiles.begin()->second.shell_width();

  for (int iteration = 1; iteration <= 200; ++iteration) {
    recompute_pseudodensity(contributions, partial_density, pseudodensity);
    accumulate_statistics(contributions, partial_density, pseudodensity, core_density,
                          grid.volume_element, summed_density, summed_points, population);
    Real change = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      change = std::max(change, std::abs(population[atom] - old_population[atom]));
    }
    old_population = population;
    if (change < kChargeConvergenceTolerance && iteration > 5) break;
    update_partial_density(partial_density, summed_density, summed_points, shell_width);
  }

  std::vector<Real> correction(system.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    correction[atom] = target_core_electrons[atom] - population[atom];
  }
  for (int iteration = 1; iteration <= 40; ++iteration) {
    std::vector<Real> sum_cubes(system.size(), 0.0);
    std::vector<Real> max_density(system.size(), 0.0);
    for (std::size_t atom = 0; atom < contributions.size(); ++atom) {
      for (const auto& contribution : contributions[atom]) {
        if (pseudodensity[contribution.index] > kZeroTolerance) {
          const Real local = partial_density[atom][contribution.shell] *
                             core_density[contribution.index] /
                             pseudodensity[contribution.index];
          sum_cubes[atom] += local * local * local;
          max_density[atom] = std::max(max_density[atom], local);
        }
      }
    }
    std::vector<Real> factor(system.size(), 0.0);
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      if (sum_cubes[atom] > kZeroTolerance * kZeroTolerance * kZeroTolerance &&
          max_density[atom] > kZeroTolerance) {
        factor[atom] = correction[atom] / (sum_cubes[atom] * grid.volume_element);
        factor[atom] = std::min(factor[atom],
                                0.25 / (max_density[atom] * max_density[atom]));
      }
    }
    std::vector<Real> corrected_density(grid.size(), 0.0);
    for (std::size_t atom = 0; atom < contributions.size(); ++atom) {
      for (const auto& contribution : contributions[atom]) {
        if (pseudodensity[contribution.index] > kZeroTolerance) {
          const Real local = partial_density[atom][contribution.shell] *
                             core_density[contribution.index] /
                             pseudodensity[contribution.index];
          if (local > kZeroTolerance * kZeroTolerance) {
            corrected_density[contribution.index] +=
                local / std::sqrt(1.0 - 2.0 * factor[atom] * local * local);
          }
        }
      }
    }
    core_density = std::move(corrected_density);
    accumulate_statistics(contributions, partial_density, pseudodensity, core_density,
                          grid.volume_element, summed_density, summed_points, population);
    Real max_correction = 0.0;
    for (std::size_t atom = 0; atom < system.size(); ++atom) {
      correction[atom] = target_core_electrons[atom] - population[atom];
      max_correction = std::max(max_correction, std::abs(correction[atom]));
    }
    if (max_correction < kChargeConvergenceTolerance) break;
    update_partial_density(partial_density, summed_density, summed_points, shell_width);
    recompute_pseudodensity(contributions, partial_density, pseudodensity);
  }

  CoreReconstructionResult result;
  result.added_electrons_per_atom = population;
  for (std::size_t index = 0; index < core_density.size(); ++index) {
    result.added_electrons += core_density[index] * grid.volume_element;
  }
  return result;
}

}  // namespace densityforge
