#include "densityforge/stockholder.hpp"

#include "densityforge/geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace densityforge {
namespace {

Real inverse_column_norm(const Mat3& inverse, std::size_t axis) {
  Real squared = 0.0;
  for (std::size_t row = 0; row < 3; ++row) {
    squared += inverse[row][axis] * inverse[row][axis];
  }
  return std::sqrt(squared);
}

Real raised_weight(Real weight, Real power) {
  if (power == 1.0) return weight;
  if (power == 4.0) {
    const Real squared = weight * weight;
    return squared * squared;
  }
  return std::pow(weight, power);
}

struct CandidateIncidences {
  std::size_t grid_index = 0;
  std::size_t shell = 0;
  std::array<int, 3> shift{0, 0, 0};
};

}  // namespace

PartitionGeometry build_partition_geometry(const System& system, const DensityGrid& grid,
                                           Real cutoff_bohr, std::size_t nshells) {
  system.validate();
  grid.validate();
  if (cutoff_bohr <= 0.0 || nshells == 0) {
    throw Error("invalid partition geometry parameters");
  }
  const Real shell_width = cutoff_bohr / static_cast<Real>(nshells);
  PartitionGeometry geometry;
  geometry.incidences.resize(system.size());
  const auto inverse_grid = inverse(grid.grid_vectors);
  if (!inverse_grid) throw Error("partition grid vectors are singular");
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

  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    auto& incidences = geometry.incidences[atom];
    auto build_bruteforce = [&]() {
      std::vector<Vec3> shifts;
      for (std::size_t i = 0; i < grid.shape[0]; ++i) {
        for (std::size_t j = 0; j < grid.shape[1]; ++j) {
          for (std::size_t k = 0; k < grid.shape[2]; ++k) {
            const std::size_t index =
                (i * grid.shape[1] + j) * grid.shape[2] + k;
            const Vec3 point = grid.point(i, j, k);
            periodic_image_shifts(system, point, system.R[atom], cutoff_bohr, shifts);
            for (const Vec3& shift : shifts) {
              const Real radius = norm(sub(sub(point, system.R[atom]), shift));
              const Real shell = std::ceil(radius / shell_width + 1e-10);
              if (shell >= 1.0 && shell <= static_cast<Real>(nshells)) {
                incidences.push_back({index, static_cast<std::size_t>(shell) - 1});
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
        const Real bound = cutoff_bohr * inverse_column_norm(*inverse_cell, axis);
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
            const Real bound = cutoff_bohr * inverse_column_norm(*inverse_grid, axis);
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
      geometry.evaluated_images += incidences.size();
      continue;
    }

    std::vector<CandidateIncidences> candidates;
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
            if (radius >= cutoff_bohr) continue;
            const Real shell = std::ceil(radius / shell_width + 1e-10);
            if (shell >= 1.0 && shell <= static_cast<Real>(nshells)) {
              candidates.push_back(
                  CandidateIncidences{index, static_cast<std::size_t>(shell) - 1, image});
            }
          }
        }
      }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const CandidateIncidences& left, const CandidateIncidences& right) {
                if (left.grid_index != right.grid_index) {
                  return left.grid_index < right.grid_index;
                }
                return left.shift < right.shift;
              });
    incidences.reserve(candidates.size());
    for (const auto& candidate : candidates) {
      incidences.push_back({candidate.grid_index, candidate.shell});
    }
    geometry.evaluated_images += incidences.size();
  }
  return geometry;
}

ProfilePartitionResult partition_profiles(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, bool compute_shells, bool validate_inputs) {
  if (validate_inputs) {
    system.validate();
    grid.validate();
  }
  if (profiles.size() != system.size() || geometry.incidences.size() != system.size()) {
    throw Error("profile/atom/geometry size mismatch");
  }
  std::size_t nshells = 0;
  for (const auto& profile : profiles) {
    if (profile.empty()) {
      throw Error("empty atom profile");
    }
    if (nshells == 0) {
      nshells = profile.size();
    } else if (nshells != profile.size()) {
      throw Error("inconsistent atom profile shell counts");
    }
  }

  std::vector<std::vector<Real>> powered_profiles;
  const std::vector<std::vector<Real>>* active_profiles = &profiles;
  if (localized_power != 1.0) {
    powered_profiles = profiles;
    for (auto& profile : powered_profiles) {
      for (Real& value : profile) value = raised_weight(value, localized_power);
    }
    active_profiles = &powered_profiles;
  }

  std::vector<Real> denominator(grid.size(), 0.0);
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      const Real weight = (*active_profiles)[atom][incidence.shell];
      denominator[incidence.grid_index] += weight;
    }
  }

  ProfilePartitionResult result;
  result.populations.assign(system.size(), 0.0);
  if (compute_shells) {
    result.shells.resize(system.size());
    for (auto& shells : result.shells) {
      shells.sum_density.assign(nshells, 0.0);
      shells.sum_weighted_density.assign(nshells, 0.0);
      shells.sum_weighted_points.assign(nshells, 0.0);
      shells.sum_points.assign(nshells, 0);
    }
  }

  std::vector<Real> fraction_sum(grid.size(), 0.0);
  Real min_density = std::numeric_limits<Real>::infinity();
  Real negative_integral = 0.0;
  for (std::size_t atom = 0; atom < system.size(); ++atom) {
    for (const auto& incidence : geometry.incidences[atom]) {
      const Real denom = denominator[incidence.grid_index];
      if (denom <= denominator_tolerance) {
        continue;
      }
      const Real weight = (*active_profiles)[atom][incidence.shell];
      const Real fraction = weight / denom;
      const Real rho = grid.rho[incidence.grid_index];
      const Real local_density = fraction * rho;
      result.populations[atom] += local_density * grid.volume_element;
      fraction_sum[incidence.grid_index] += fraction;
      if (compute_shells) {
        auto& shells = result.shells[atom];
        shells.sum_density[incidence.shell] += local_density;
        shells.sum_weighted_density[incidence.shell] += fraction * local_density;
        shells.sum_weighted_points[incidence.shell] += fraction;
        shells.sum_points[incidence.shell] += 1;
      }
    }
  }

  Real uncovered_integral = 0.0;
  std::size_t uncovered_points = 0;
  Real max_fraction_error = 0.0;
  Real integrated_density = 0.0;
  for (std::size_t index = 0; index < grid.size(); ++index) {
    const Real rho = grid.rho[index];
    integrated_density += rho;
    min_density = std::min(min_density, rho);
    if (rho < 0.0) {
      negative_integral += rho * grid.volume_element;
    }
    if (denominator[index] <= denominator_tolerance) {
      if (rho != 0.0) {
        ++uncovered_points;
        uncovered_integral += rho * grid.volume_element;
      }
    } else {
      max_fraction_error = std::max(max_fraction_error,
                                    std::abs(fraction_sum[index] - 1.0));
    }
  }

  result.diagnostics["integrated_electrons"] = integrated_density * grid.volume_element;
  result.diagnostics["min_density"] = min_density;
  result.diagnostics["negative_density_integral"] = negative_integral;
  result.diagnostics["uncovered_density_integral"] = uncovered_integral;
  result.diagnostics["uncovered_density_points"] = static_cast<Real>(uncovered_points);
  result.diagnostics["max_fraction_sum_error"] = max_fraction_error;
  result.diagnostics["evaluated_atom_images"] =
      static_cast<Real>(geometry.evaluated_images);
  return result;
}

#ifndef DENSITYFORGE_USE_CUDA
ProfilePartitionResult partition_profiles_cuda(
    const System&, const DensityGrid&, const PartitionGeometry&,
    const std::vector<std::vector<Real>>&, Real, Real, bool) {
  throw Error("CUDA backend was not built; configure with -DDENSITYFORGE_USE_CUDA=ON");
}

CudaPartitionWorkspacePtr create_cuda_partition_workspace(
    const System&, const DensityGrid&, const PartitionGeometry&, std::size_t) {
  throw Error("CUDA backend was not built; configure with -DDENSITYFORGE_USE_CUDA=ON");
}

ProfilePartitionResult partition_profiles_cuda(
    const System&, const DensityGrid&, const PartitionGeometry&,
    const std::vector<std::vector<Real>>&, Real, Real, bool, bool,
    CudaPartitionWorkspacePtr) {
  throw Error("CUDA backend was not built; configure with -DDENSITYFORGE_USE_CUDA=ON");
}

ProfilePartitionVjpResult partition_profiles_vjp_cuda(
    const System&, const DensityGrid&, const PartitionGeometry&,
    const std::vector<std::vector<Real>>&, Real, Real,
    const std::vector<Real>&, CudaPartitionWorkspacePtr) {
  throw Error("CUDA backend was not built; configure with -DDENSITYFORGE_USE_CUDA=ON");
}

ProfilePartitionVjpResult partition_profiles_vjp_cuda(
    const System&, const DensityGrid&, const PartitionGeometry&,
    const std::vector<std::vector<Real>>&, Real, Real,
    const std::vector<Real>&) {
  throw Error("CUDA backend was not built; configure with -DDENSITYFORGE_USE_CUDA=ON");
}
#endif

}  // namespace densityforge
