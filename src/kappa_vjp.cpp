#include "densityforge/kappa.hpp"

#include <algorithm>
#include <cmath>

namespace densityforge {
namespace {

constexpr Real kBranchTolerance = 1e-12;

enum class KappaBranch { Exponential, Floor, Reset };

struct KappaDetails {
  KappaRenormalizationResult result;
  std::vector<KappaBranch> branch;
};

bool near_equality(Real left, Real right, Real scale) {
  return std::abs(left - right) <=
         kBranchTolerance * std::max<Real>(1.0, scale);
}

KappaDetails kappa_details(const std::vector<std::vector<Real>> &profile,
                           const std::vector<Real> &old_renormalization,
                           const std::vector<Real> &valence_population,
                           const std::vector<Real> &slope, Real tolerance) {
  const std::size_t atom_count = profile.size();
  if (atom_count == 0 || old_renormalization.size() != atom_count ||
      valence_population.size() != atom_count || slope.size() != atom_count) {
    throw Error("invalid kappa renormalization input sizes");
  }
  const std::size_t shell_count = profile.front().size();
  if (shell_count == 0)
    throw Error("empty kappa profile shell dimension");
  if (!(tolerance >= 0.0) || !std::isfinite(tolerance)) {
    throw Error("invalid kappa tolerance");
  }

  KappaDetails details;
  details.result.profile.assign(atom_count,
                                std::vector<Real>(shell_count, 0.0));
  details.result.renormalization.assign(atom_count, 1.0);
  details.branch.assign(atom_count, KappaBranch::Reset);

  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (profile[atom].size() != shell_count) {
      throw Error("inconsistent kappa profile shell dimensions");
    }
    const Real old = old_renormalization[atom];
    const Real population = valence_population[atom];
    const Real current_slope = slope[atom];
    if (!(old > 0.0) || !std::isfinite(old) || !std::isfinite(population) ||
        !std::isfinite(current_slope)) {
      throw Error("invalid kappa atom input");
    }
    for (Real value : profile[atom]) {
      if (!std::isfinite(value))
        throw Error("non-finite kappa profile");
    }

    const Real slope_scale = std::max<Real>(
        1.0, std::max(std::abs(current_slope), std::abs(tolerance)));
    if (near_equality(current_slope, tolerance, slope_scale)) {
      throw Error("weakly active kappa slope branch");
    }

    Real updated = 1.0;
    if (current_slope > tolerance) {
      const Real exponent = -population / current_slope;
      const Real exponential = std::exp(exponent);
      const Real candidate = old * exponential;
      if (!std::isfinite(exponential) || !std::isfinite(candidate)) {
        throw Error("non-finite kappa exponential candidate");
      }
      const Real candidate_scale = std::max<Real>(1.0, std::abs(candidate));
      if (near_equality(candidate, 1.0, candidate_scale)) {
        throw Error("weakly active kappa floor branch");
      }
      if (candidate > 1.0) {
        updated = candidate;
        details.branch[atom] = KappaBranch::Exponential;
        ++details.result.exponential_updates;
      } else {
        details.branch[atom] = KappaBranch::Floor;
        ++details.result.floor_updates;
      }
    } else {
      ++details.result.reset_updates;
    }

    details.result.renormalization[atom] = updated;
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      details.result.profile[atom][shell] =
          (profile[atom][shell] / old) * updated;
      if (!std::isfinite(details.result.profile[atom][shell])) {
        throw Error("non-finite kappa updated profile");
      }
    }
  }
  return details;
}

} // namespace

KappaRenormalizationResult
kappa_renormalization(const std::vector<std::vector<Real>> &profile,
                      const std::vector<Real> &old_renormalization,
                      const std::vector<Real> &valence_population,
                      const std::vector<Real> &slope, Real tolerance) {
  return kappa_details(profile, old_renormalization, valence_population, slope,
                       tolerance)
      .result;
}

KappaRenormalizationVjpResult kappa_renormalization_vjp(
    const std::vector<std::vector<Real>> &profile,
    const std::vector<Real> &old_renormalization,
    const std::vector<Real> &valence_population, const std::vector<Real> &slope,
    Real tolerance, const std::vector<std::vector<Real>> &upstream_profile,
    const std::vector<Real> &upstream_renormalization) {
  const auto details = kappa_details(profile, old_renormalization,
                                     valence_population, slope, tolerance);
  const std::size_t atom_count = profile.size();
  const std::size_t shell_count = profile.front().size();
  if (upstream_profile.size() != atom_count ||
      upstream_renormalization.size() != atom_count) {
    throw Error("kappa upstream size mismatch");
  }

  KappaRenormalizationVjpResult result;
  result.profile = details.result.profile;
  result.renormalization = details.result.renormalization;
  result.exponential_updates = details.result.exponential_updates;
  result.floor_updates = details.result.floor_updates;
  result.reset_updates = details.result.reset_updates;
  result.profile_gradient.assign(atom_count,
                                 std::vector<Real>(shell_count, 0.0));
  result.renormalization_gradient.assign(atom_count, 0.0);
  result.valence_population_gradient.assign(atom_count, 0.0);
  result.slope_gradient.assign(atom_count, 0.0);

  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (upstream_profile[atom].size() != shell_count ||
        !std::isfinite(upstream_renormalization[atom])) {
      throw Error("kappa upstream dimension mismatch");
    }
    Real bar_updated = upstream_renormalization[atom];
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      const Real upstream = upstream_profile[atom][shell];
      if (!std::isfinite(upstream)) {
        throw Error("non-finite kappa upstream profile");
      }
      bar_updated +=
          upstream * profile[atom][shell] / old_renormalization[atom];
    }

    const Real old = old_renormalization[atom];
    const Real updated = details.result.renormalization[atom];
    if (details.branch[atom] == KappaBranch::Exponential) {
      const Real current_slope = slope[atom];
      const Real population = valence_population[atom];
      const Real factor = updated / old;
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        result.profile_gradient[atom][shell] =
            upstream_profile[atom][shell] * factor;
      }
      result.renormalization_gradient[atom] =
          upstream_renormalization[atom] * factor;
      result.valence_population_gradient[atom] =
          -bar_updated * updated / current_slope;
      result.slope_gradient[atom] =
          bar_updated * updated * population / (current_slope * current_slope);
    } else {
      for (std::size_t shell = 0; shell < shell_count; ++shell) {
        result.profile_gradient[atom][shell] =
            upstream_profile[atom][shell] / old;
        result.renormalization_gradient[atom] -=
            upstream_profile[atom][shell] * profile[atom][shell] / (old * old);
      }
    }
  }
  return result;
}

} // namespace densityforge
