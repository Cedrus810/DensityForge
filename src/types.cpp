#include "densityforge/types.hpp"

#include "densityforge/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace densityforge {
namespace {

bool finite_real(Real x) { return std::isfinite(x); }

bool finite_vec(const Vec3& v) {
  return finite_real(v[0]) && finite_real(v[1]) && finite_real(v[2]);
}

}  // namespace

void System::validate() const {
  if (Z.empty()) {
    throw Error("system contains no atoms");
  }
  if (Z.size() != R.size()) {
    throw Error("system Z and R sizes differ");
  }
  if (!n_core.empty() && n_core.size() != Z.size()) {
    throw Error("system n_core size differs from atom count");
  }
  if (!core_population.empty() && core_population.size() != Z.size()) {
    throw Error("system core_population size differs from atom count");
  }
  for (std::size_t i = 0; i < Z.size(); ++i) {
    if (Z[i] <= 0 || Z[i] > 118) {
      throw Error("atomic number out of range");
    }
    if (!finite_vec(R[i])) {
      throw Error("non-finite atomic coordinate");
    }
    if (!n_core.empty() && (n_core[i] < 0 || n_core[i] > Z[i])) {
      throw Error("core-electron count out of range");
    }
  }
  if (!finite_real(total_charge)) {
    throw Error("non-finite total charge");
  }
  const bool any_pbc = pbc[0] || pbc[1] || pbc[2];
  if (any_pbc && !cell.has_value()) {
    throw Error("periodic system requires a cell");
  }
  if (cell.has_value()) {
    for (const auto& row : *cell) {
      if (!finite_vec(row)) {
        throw Error("non-finite cell vector");
      }
    }
  }
}

Vec3 DensityGrid::point(std::size_t i, std::size_t j, std::size_t k) const {
  return add(origin, add(scale(grid_vectors[0], static_cast<Real>(i)),
                         add(scale(grid_vectors[1], static_cast<Real>(j)),
                             scale(grid_vectors[2], static_cast<Real>(k)))));
}

Real DensityGrid::integrate() const {
  Real sum = 0.0;
  for (Real value : rho) {
    sum += value;
  }
  return sum * volume_element;
}

void DensityGrid::validate() const {
  if (shape[0] == 0 || shape[1] == 0 || shape[2] == 0) {
    throw Error("grid shape must be nonzero");
  }
  const std::size_t expected = shape[0] * shape[1] * shape[2];
  if (rho.size() != expected) {
    throw Error("grid density size does not match shape");
  }
  if (!finite_real(volume_element) || volume_element <= 0.0) {
    throw Error("grid volume element must be positive and finite");
  }
  if (!finite_vec(origin)) {
    throw Error("non-finite grid origin");
  }
  for (const auto& row : grid_vectors) {
    if (!finite_vec(row)) {
      throw Error("non-finite grid vector");
    }
  }
  for (Real value : rho) {
    if (!finite_real(value)) {
      throw Error("non-finite grid density");
    }
  }
}

Real RadialProfile::shell_width() const {
  if (shell_density.empty() || cutoff_bohr <= 0.0) {
    throw Error("invalid radial profile");
  }
  return cutoff_bohr / static_cast<Real>(shell_density.size());
}

bool ReferenceLibrary::has(int atomic_number, int charge) const {
  return profiles.find({atomic_number, charge}) != profiles.end();
}

const RadialProfile& ReferenceLibrary::at(int atomic_number, int charge) const {
  const auto it = profiles.find({atomic_number, charge});
  if (it == profiles.end()) {
    throw Error("missing reference profile for Z=" + std::to_string(atomic_number) +
                " q=" + std::to_string(charge));
  }
  return it->second;
}

std::vector<int> ReferenceLibrary::charges_for(int atomic_number) const {
  std::vector<int> charges;
  for (const auto& entry : profiles) {
    if (entry.first.first == atomic_number) {
      charges.push_back(entry.first.second);
    }
  }
  return charges;
}

Real ReferenceLibrary::weight(int atomic_number, Real charge, Real radius) const {
  if (!std::isfinite(charge) || !std::isfinite(radius) || radius < 0.0) {
    throw Error("invalid reference query");
  }
  const auto charges = charges_for(atomic_number);
  if (charges.empty()) {
    throw Error("no reference profiles for Z=" + std::to_string(atomic_number));
  }

  const auto evaluate_integer = [&](int q) {
    const RadialProfile& profile = at(atomic_number, q);
    if (radius >= profile.cutoff_bohr) {
      return 0.0;
    }
    const Real scaled = radius / profile.shell_width() + 1e-10;
    const std::size_t shell = static_cast<std::size_t>(std::ceil(scaled));
    if (shell == 0 || shell > profile.shell_density.size()) {
      return 0.0;
    }
    return profile.shell_density[shell - 1];
  };

  const int nearest = static_cast<int>(std::round(charge));
  if (std::abs(charge - static_cast<Real>(nearest)) <= 1e-12 &&
      has(atomic_number, nearest)) {
    return evaluate_integer(nearest);
  }

  const int lower = static_cast<int>(std::floor(charge));
  const int upper = lower + 1;
  if (has(atomic_number, lower) && has(atomic_number, upper)) {
    const Real fraction = charge - static_cast<Real>(lower);
    return (1.0 - fraction) * evaluate_integer(lower) + fraction * evaluate_integer(upper);
  }

  const auto lower_it = std::lower_bound(charges.begin(), charges.end(), charge);
  if (lower_it != charges.end() && std::abs(static_cast<Real>(*lower_it) - charge) <= 1e-12) {
    return evaluate_integer(*lower_it);
  }
  if (lower_it != charges.begin() && lower_it != charges.end()) {
    const int upper_charge = *lower_it;
    const int lower_charge = *std::prev(lower_it);
    const Real fraction = (charge - static_cast<Real>(lower_charge)) /
                          static_cast<Real>(upper_charge - lower_charge);
    return (1.0 - fraction) * evaluate_integer(lower_charge) +
           fraction * evaluate_integer(upper_charge);
  }

  const int endpoint = (lower_it == charges.end()) ? charges.back() : charges.front();
  const Real endpoint_weight = evaluate_integer(endpoint);
  const int endpoint_electrons = atomic_number - endpoint;
  if (endpoint_electrons <= 0) {
    return 0.0;
  }
  const Real electron_ratio = (static_cast<Real>(atomic_number) - charge) /
                              static_cast<Real>(endpoint_electrons);
  return endpoint_weight * electron_ratio;
}

}  // namespace densityforge
