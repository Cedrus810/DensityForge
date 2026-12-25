#include "densityforge/weighted_average.hpp"

#include <algorithm>
#include <cmath>

namespace densityforge {
namespace {

constexpr Real kBranchTolerance = 1e-12;

struct WeightedAverageDetails {
  WeightedSphericalAverageResult result;
  std::vector<std::vector<Real>> numerator;
  std::vector<std::vector<Real>> denominator;
};

WeightedAverageDetails weighted_average_details(
    const std::vector<std::vector<Real>> &sum_density,
    const std::vector<std::vector<Real>> &sum_weighted_density,
    const std::vector<std::vector<Real>> &sum_weighted_points,
    const std::vector<std::vector<std::size_t>> &sum_points,
    Real volume_element) {
  const std::size_t atom_count = sum_density.size();
  if (atom_count == 0 || sum_weighted_density.size() != atom_count ||
      sum_weighted_points.size() != atom_count ||
      sum_points.size() != atom_count) {
    throw Error("invalid weighted spherical average input sizes");
  }
  const std::size_t shell_count = sum_density.front().size();
  if (shell_count == 0)
    throw Error("empty weighted spherical average shell dimension");
  if (!(volume_element > 0.0) || !std::isfinite(volume_element)) {
    throw Error("invalid weighted spherical average volume element");
  }

  WeightedAverageDetails details;
  details.result.density.assign(atom_count,
                                std::vector<Real>(shell_count, 0.0));
  details.result.slope.assign(atom_count, 0.0);
  details.numerator.assign(atom_count, std::vector<Real>(shell_count, 0.0));
  details.denominator.assign(atom_count, std::vector<Real>(shell_count, 0.0));

  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (sum_density[atom].size() != shell_count ||
        sum_weighted_density[atom].size() != shell_count ||
        sum_weighted_points[atom].size() != shell_count ||
        sum_points[atom].size() != shell_count) {
      throw Error("inconsistent weighted spherical average shell dimensions");
    }
    Real slope_sum = 0.0;
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      const Real density = sum_density[atom][shell];
      const Real weighted_density = sum_weighted_density[atom][shell];
      const Real weighted_points = sum_weighted_points[atom][shell];
      const auto count = sum_points[atom][shell];
      if (!std::isfinite(density) || !std::isfinite(weighted_density) ||
          !std::isfinite(weighted_points)) {
        throw Error("non-finite weighted spherical average statistic");
      }
      if (count == 0) {
        if (density != 0.0 || weighted_density != 0.0 ||
            weighted_points != 0.0) {
          throw Error("empty weighted spherical average shell carries nonzero "
                      "statistics");
        }
        ++details.result.empty_shells;
        continue;
      }
      const Real count_real = static_cast<Real>(count);
      if (weighted_points < 0.0 || weighted_points > count_real) {
        throw Error("weighted spherical average points outside shell count");
      }
      const Real denominator = count_real - 0.8 * weighted_points;
      if (!(denominator > kBranchTolerance * std::max<Real>(1.0, count_real))) {
        throw Error("singular weighted spherical average denominator");
      }
      const Real spherical = density / count_real;
      const Real numerator =
          density - weighted_density + 0.2 * weighted_points * spherical;
      details.numerator[atom][shell] = numerator;
      details.denominator[atom][shell] = denominator;
      details.result.density[atom][shell] = numerator / denominator;
      slope_sum += density - weighted_density;
      ++details.result.nonempty_shells;
    }
    details.result.slope[atom] = volume_element * slope_sum;
  }
  return details;
}

} // namespace

WeightedSphericalAverageResult weighted_spherical_average(
    const std::vector<std::vector<Real>> &sum_density,
    const std::vector<std::vector<Real>> &sum_weighted_density,
    const std::vector<std::vector<Real>> &sum_weighted_points,
    const std::vector<std::vector<std::size_t>> &sum_points,
    Real volume_element) {
  return weighted_average_details(sum_density, sum_weighted_density,
                                  sum_weighted_points, sum_points,
                                  volume_element)
      .result;
}

WeightedSphericalAverageVjpResult weighted_spherical_average_vjp(
    const std::vector<std::vector<Real>> &sum_density,
    const std::vector<std::vector<Real>> &sum_weighted_density,
    const std::vector<std::vector<Real>> &sum_weighted_points,
    const std::vector<std::vector<std::size_t>> &sum_points,
    Real volume_element, const std::vector<std::vector<Real>> &upstream_density,
    const std::vector<Real> &upstream_slope) {
  const auto details =
      weighted_average_details(sum_density, sum_weighted_density,
                               sum_weighted_points, sum_points, volume_element);
  const std::size_t atom_count = sum_density.size();
  const std::size_t shell_count = sum_density.front().size();
  if (upstream_density.size() != atom_count ||
      upstream_slope.size() != atom_count) {
    throw Error("weighted spherical average upstream size mismatch");
  }
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    if (upstream_density[atom].size() != shell_count ||
        !std::isfinite(upstream_slope[atom])) {
      throw Error("weighted spherical average upstream dimension mismatch");
    }
    for (Real value : upstream_density[atom]) {
      if (!std::isfinite(value)) {
        throw Error("non-finite weighted spherical average upstream density");
      }
    }
  }

  WeightedSphericalAverageVjpResult result;
  result.density = details.result.density;
  result.slope = details.result.slope;
  result.nonempty_shells = details.result.nonempty_shells;
  result.empty_shells = details.result.empty_shells;
  result.sum_density_gradient.assign(atom_count,
                                     std::vector<Real>(shell_count, 0.0));
  result.sum_weighted_density_gradient.assign(
      atom_count, std::vector<Real>(shell_count, 0.0));
  result.sum_weighted_points_gradient.assign(
      atom_count, std::vector<Real>(shell_count, 0.0));

  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    Real slope_sum = 0.0;
    for (std::size_t shell = 0; shell < shell_count; ++shell) {
      const auto count = sum_points[atom][shell];
      if (count == 0)
        continue;
      const Real count_real = static_cast<Real>(count);
      const Real density = sum_density[atom][shell];
      const Real weighted_density = sum_weighted_density[atom][shell];
      const Real weighted_points = sum_weighted_points[atom][shell];
      const Real denominator = details.denominator[atom][shell];
      const Real value = details.result.density[atom][shell];
      const Real upstream = upstream_density[atom][shell];
      const Real bar_numerator = upstream / denominator;
      const Real bar_denominator = -upstream * value / denominator;
      result.sum_density_gradient[atom][shell] +=
          bar_numerator * (1.0 + 0.2 * weighted_points / count_real);
      result.sum_weighted_density_gradient[atom][shell] -= bar_numerator;
      result.sum_weighted_points_gradient[atom][shell] +=
          0.2 * bar_numerator * density / count_real - 0.8 * bar_denominator;
      result.sum_density_gradient[atom][shell] +=
          upstream_slope[atom] * volume_element;
      result.sum_weighted_density_gradient[atom][shell] -=
          upstream_slope[atom] * volume_element;
      slope_sum += density - weighted_density;
    }
    result.volume_element_gradient += upstream_slope[atom] * slope_sum;
  }
  return result;
}

} // namespace densityforge
