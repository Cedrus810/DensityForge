#include "densityforge/reference.hpp"

#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using namespace densityforge;

Real interpolation_objective(const std::vector<Real>& lower,
                             const std::vector<Real>& upper, Real charge,
                             const std::vector<Real>& upstream) {
  Real value = 0.0;
  for (std::size_t k = 0; k < lower.size(); ++k) {
    const Real density = (1.0 - charge) * lower[k] + charge * upper[k];
    value += upstream[k] * density;
  }
  return value;
}

void check_vector_close(const std::vector<Real>& actual,
                        const std::vector<Real>& expected, Real tolerance,
                        const std::string& label) {
  test::check(actual.size() == expected.size(), label + " size mismatch");
  for (std::size_t k = 0; k < actual.size(); ++k) {
    test::check_close(actual[k], expected[k], tolerance,
                      label + " index " + std::to_string(k));
  }
}

void primitive_finite_difference() {
  const std::vector<Real> lower{1.0, 2.0, 3.0};
  const std::vector<Real> upper{3.0, 1.0, 4.0};
  const std::vector<Real> upstream{0.5, -1.0, 2.0};
  constexpr Real charge = 0.25;
  const auto result = interpolate_reference_density_vjp(
      lower, upper, 0, 1, charge, upstream);
  check_vector_close(result.density, {1.5, 1.75, 3.25}, 1e-14,
                     "reference interpolation density");
  test::check_close(result.fraction, charge, 0.0, "reference interpolation fraction");
  test::check(result.lower_charge == 0 && result.upper_charge == 1,
              "reference interpolation node charges");

  constexpr Real step = 1e-6;
  const Real numerical_charge =
      (interpolation_objective(lower, upper, charge + step, upstream) -
       interpolation_objective(lower, upper, charge - step, upstream)) /
      (2.0 * step);
  test::check_close(result.charge_gradient, numerical_charge, 1e-9,
                    "reference interpolation charge finite difference");
  for (std::size_t k = 0; k < lower.size(); ++k) {
    auto lower_plus = lower;
    auto lower_minus = lower;
    lower_plus[k] += step;
    lower_minus[k] -= step;
    const Real numerical_lower =
        (interpolation_objective(lower_plus, upper, charge, upstream) -
         interpolation_objective(lower_minus, upper, charge, upstream)) /
        (2.0 * step);
    test::check_close(result.lower_density_gradient[k], numerical_lower, 1e-9,
                      "reference lower node finite difference");

    auto upper_plus = upper;
    auto upper_minus = upper;
    upper_plus[k] += step;
    upper_minus[k] -= step;
    const Real numerical_upper =
        (interpolation_objective(lower, upper_plus, charge, upstream) -
         interpolation_objective(lower, upper_minus, charge, upstream)) /
        (2.0 * step);
    test::check_close(result.upper_density_gradient[k], numerical_upper, 1e-9,
                      "reference upper node finite difference");
  }
}

ReferenceLibrary synthetic_library() {
  ReferenceLibrary library;
  for (int charge : {-1, 0, 1}) {
    RadialProfile profile;
    profile.atomic_number = 1;
    profile.charge = charge;
    profile.electron_count = 1 - charge;
    profile.cutoff_bohr = 10.0;
    profile.raw_shell_density.assign(10, 0.1 + 0.02 * (charge + 1));
    profile.shell_density = profile.raw_shell_density;
    library.profiles[{1, charge}] = std::move(profile);
  }
  return library;
}

void library_wrapper_matches_forward() {
  const auto library = synthetic_library();
  const std::vector<Real> upstream(10, 0.7);
  constexpr Real charge = -0.5;
  const auto result =
      reference_density_for_charge_vjp(library, 1, charge, upstream);
  const auto forward = reference_density_for_charge(library, 1, charge);
  check_vector_close(result.density, forward, 1e-13,
                     "reference VJP wrapper forward density");
  test::check(result.lower_charge == -1 && result.upper_charge == 0,
              "reference VJP wrapper adjacent nodes");
  for (std::size_t k = 0; k < upstream.size(); ++k) {
    test::check_close(result.lower_density_gradient[k],
                      (1.0 - result.fraction) * upstream[k], 1e-14,
                      "reference VJP wrapper lower node gradient");
    test::check_close(result.upper_density_gradient[k],
                      result.fraction * upstream[k], 1e-14,
                      "reference VJP wrapper upper node gradient");
  }

  constexpr Real step = 1e-6;
  auto objective = [&](Real q) {
    const auto density = reference_density_for_charge(library, 1, q);
    Real value = 0.0;
    for (std::size_t k = 0; k < density.size(); ++k) {
      value += upstream[k] * density[k];
    }
    return value;
  };
  const Real numerical_charge =
      (objective(charge + step) - objective(charge - step)) / (2.0 * step);
  test::check_close(result.charge_gradient, numerical_charge, 1e-8,
                    "reference VJP wrapper charge finite difference");
}

void electron_conservation_gradient() {
  const auto library = synthetic_library();
  constexpr std::size_t shell_count = 10;
  constexpr Real cutoff_bohr = 10.0;
  constexpr Real pi = 3.14159265358979323846;
  const Real dr = cutoff_bohr / static_cast<Real>(shell_count);
  std::vector<Real> volume(shell_count);
  for (std::size_t k = 0; k < shell_count; ++k) {
    const Real outer = static_cast<Real>(k + 1);
    const Real inner = static_cast<Real>(k);
    volume[k] = (4.0 * pi / 3.0) * (outer * outer * outer - inner * inner * inner) *
                dr * dr * dr;
  }

  constexpr Real charge = -0.5;
  const auto result = reference_density_for_charge_vjp(library, 1, charge, volume);
  Real integral = 0.0;
  Real node_gradient_sum = 0.0;
  for (std::size_t k = 0; k < shell_count; ++k) {
    integral += result.density[k] * volume[k];
    node_gradient_sum +=
        result.lower_density_gradient[k] + result.upper_density_gradient[k];
  }
  test::check_close(integral, 1.0 - charge, 1e-10,
                    "reference VJP electron integral");
  test::check_close(result.charge_gradient, -1.0, 1e-10,
                    "reference VJP electron conservation charge gradient");
  Real total_volume = 0.0;
  for (Real value : volume) total_volume += value;
  test::check_close(node_gradient_sum, total_volume, 1e-10,
                    "reference VJP node gradient volume sum");
}

void invalid_inputs_and_nodes() {
  const std::vector<Real> density{1.0, 2.0};
  const std::vector<Real> upstream{1.0, 1.0};
  test::check_throws(
      [&] {
        (void)interpolate_reference_density_vjp({}, {}, 0, 1, 0.5, {});
      },
      "empty reference interpolation");
  test::check_throws(
      [&] {
        (void)interpolate_reference_density_vjp(density, density, 0, 2, 0.5,
                                                upstream);
      },
      "nonadjacent reference nodes");
  test::check_throws(
      [&] {
        (void)interpolate_reference_density_vjp(density, density, 0, 1, 0.0,
                                                upstream);
      },
      "reference interpolation lower endpoint");
  test::check_throws(
      [&] {
        (void)interpolate_reference_density_vjp(density, density, 0, 1, 1.0,
                                                upstream);
      },
      "reference interpolation upper endpoint");
  test::check_throws(
      [&] {
        (void)interpolate_reference_density_vjp(density, density, 0, 1, 0.5,
                                                {1.0});
      },
      "reference interpolation upstream size");

  const auto library = synthetic_library();
  test::check_throws(
      [&] { (void)reference_density_for_charge_vjp(library, 1, 0.0, upstream); },
      "integer reference charge VJP node");
  test::check_throws(
      [&] { (void)reference_density_for_charge_vjp(library, 1, -1.0, upstream); },
      "reference charge VJP lower library endpoint");
  test::check_throws(
      [&] { (void)reference_density_for_charge_vjp(library, 1, 1.5, upstream); },
      "reference charge VJP outside library");
}

}  // namespace

DF_TEST(reference_interpolation_vjp_finite_difference) {
  primitive_finite_difference();
}
DF_TEST(reference_interpolation_vjp_library_wrapper) {
  library_wrapper_matches_forward();
}
DF_TEST(reference_interpolation_vjp_electron_conservation) {
  electron_conservation_gradient();
}
DF_TEST(reference_interpolation_vjp_rejects_invalid_inputs) {
  invalid_inputs_and_nodes();
}
