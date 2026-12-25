#include "densityforge/reference.hpp"

#include <algorithm>
#include <cmath>

namespace densityforge {
namespace {

constexpr Real kNodeTolerance = 1e-12;

void validate_density_vector(const std::vector<Real>& density) {
  if (density.empty()) throw Error("empty reference interpolation density");
  for (Real value : density) {
    if (!std::isfinite(value) || value < 0.0) {
      throw Error("reference interpolation requires nonnegative finite density");
    }
  }
}

}  // namespace

ReferenceInterpolationVjpResult interpolate_reference_density_vjp(
    const std::vector<Real>& lower_density, const std::vector<Real>& upper_density,
    int lower_charge, int upper_charge, Real charge,
    const std::vector<Real>& upstream_density) {
  validate_density_vector(lower_density);
  validate_density_vector(upper_density);
  if (lower_density.size() != upper_density.size() ||
      lower_density.size() != upstream_density.size()) {
    throw Error("reference interpolation density/upstream size mismatch");
  }
  const long long charge_spacing =
      static_cast<long long>(upper_charge) - static_cast<long long>(lower_charge);
  if (charge_spacing != 1) {
    throw Error("reference interpolation requires adjacent integer charge nodes");
  }
  if (!std::isfinite(charge) ||
      charge - static_cast<Real>(lower_charge) <= kNodeTolerance ||
      static_cast<Real>(upper_charge) - charge <= kNodeTolerance) {
    throw Error("reference interpolation VJP requires a strict interior charge");
  }
  for (Real value : upstream_density) {
    if (!std::isfinite(value)) throw Error("non-finite reference interpolation upstream");
  }

  const Real fraction = charge - static_cast<Real>(lower_charge);
  ReferenceInterpolationVjpResult result;
  result.density.resize(lower_density.size());
  result.lower_density_gradient.resize(lower_density.size());
  result.upper_density_gradient.resize(lower_density.size());
  result.fraction = fraction;
  result.lower_charge = lower_charge;
  result.upper_charge = upper_charge;
  for (std::size_t k = 0; k < lower_density.size(); ++k) {
    result.density[k] =
        (1.0 - fraction) * lower_density[k] + fraction * upper_density[k];
    result.charge_gradient +=
        upstream_density[k] * (upper_density[k] - lower_density[k]);
    result.lower_density_gradient[k] = (1.0 - fraction) * upstream_density[k];
    result.upper_density_gradient[k] = fraction * upstream_density[k];
  }
  return result;
}

ReferenceInterpolationVjpResult reference_density_for_charge_vjp(
    const ReferenceLibrary& reference, int atomic_number, Real charge,
    const std::vector<Real>& upstream_density) {
  if (!std::isfinite(charge)) throw Error("non-finite reference charge");
  const auto charges = reference.charges_for(atomic_number);
  if (charges.empty()) {
    throw Error("no reference profiles for Z=" + std::to_string(atomic_number));
  }
  if (charge <= static_cast<Real>(charges.front()) ||
      charge >= static_cast<Real>(charges.back())) {
    throw Error("reference charge VJP requires a strict library interior charge");
  }
  const int nearest = static_cast<int>(std::round(charge));
  if (std::abs(charge - static_cast<Real>(nearest)) <= kNodeTolerance) {
    throw Error("integer reference charge node is not differentiable");
  }

  const int upper_charge = static_cast<int>(std::ceil(charge));
  const int lower_charge = upper_charge - 1;
  if (!reference.has(atomic_number, lower_charge) ||
      !reference.has(atomic_number, upper_charge)) {
    throw Error("missing adjacent reference charge nodes");
  }
  auto lower = oxidation_density(reference, atomic_number, lower_charge);
  auto upper = oxidation_density(reference, atomic_number, upper_charge);
  return interpolate_reference_density_vjp(
      lower, upper, lower_charge, upper_charge, charge, upstream_density);
}

}  // namespace densityforge
