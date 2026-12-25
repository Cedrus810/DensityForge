#include "densityforge/weighted_average.hpp"

#include "test_framework.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace densityforge;

struct Fixture {
  std::vector<std::vector<Real>> density{{2.0, 0.8, 0.0}, {1.2, 2.5, 0.3}};
  std::vector<std::vector<Real>> weighted_density{{0.5, 0.4, 0.0},
                                                  {0.2, 1.0, 0.1}};
  std::vector<std::vector<Real>> weighted_points{{1.0, 1.5, 0.0},
                                                 {2.0, 0.5, 0.2}};
  std::vector<std::vector<std::size_t>> points{{4, 2, 0}, {3, 5, 1}};
  Real volume = 0.7;
  std::vector<std::vector<Real>> upstream{{0.3, -0.8, 1.2}, {0.7, 0.2, -0.4}};
  std::vector<Real> upstream_slope{0.6, -0.9};
};

Real objective(const Fixture &input) {
  const auto forward = weighted_spherical_average(
      input.density, input.weighted_density, input.weighted_points,
      input.points, input.volume);
  Real value = 0.0;
  for (std::size_t atom = 0; atom < input.density.size(); ++atom) {
    value += input.upstream_slope[atom] * forward.slope[atom];
    for (std::size_t shell = 0; shell < input.density[atom].size(); ++shell) {
      value += input.upstream[atom][shell] * forward.density[atom][shell];
    }
  }
  return value;
}

void check_matrix_close(const std::vector<std::vector<Real>> &actual,
                        const std::vector<std::vector<Real>> &expected,
                        Real tolerance, const std::string &label) {
  test::check(actual.size() == expected.size(), label + " atom size");
  for (std::size_t atom = 0; atom < actual.size(); ++atom) {
    test::check(actual[atom].size() == expected[atom].size(),
                label + " shell size");
    for (std::size_t shell = 0; shell < actual[atom].size(); ++shell) {
      test::check_close(actual[atom][shell], expected[atom][shell], tolerance,
                        label + " index " + std::to_string(atom) + "," +
                            std::to_string(shell));
    }
  }
}

void forward_and_finite_difference() {
  Fixture input;
  const auto result = weighted_spherical_average_vjp(
      input.density, input.weighted_density, input.weighted_points,
      input.points, input.volume, input.upstream, input.upstream_slope);
  const auto forward = weighted_spherical_average(
      input.density, input.weighted_density, input.weighted_points,
      input.points, input.volume);
  check_matrix_close(result.density, forward.density, 0.0,
                     "weighted average VJP forward density");
  test::check(result.nonempty_shells == 5,
              "weighted average nonempty shell count");
  test::check(result.empty_shells == 1, "weighted average empty shell count");
  test::check_close(forward.density[0][0], 0.5, 1e-14,
                    "weighted average forward formula");
  test::check_close(forward.slope[0], 1.33, 1e-14,
                    "weighted average slope formula");

  constexpr Real step = 1e-6;
  for (std::size_t atom = 0; atom < input.density.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.density[atom].size(); ++shell) {
      if (input.points[atom][shell] == 0)
        continue;

      auto density_plus = input;
      auto density_minus = input;
      density_plus.density[atom][shell] += step;
      density_minus.density[atom][shell] -= step;
      const Real numerical_density =
          (objective(density_plus) - objective(density_minus)) / (2.0 * step);
      test::check_close(result.sum_density_gradient[atom][shell],
                        numerical_density, 2e-8,
                        "weighted average density finite difference");

      auto weighted_plus = input;
      auto weighted_minus = input;
      weighted_plus.weighted_density[atom][shell] += step;
      weighted_minus.weighted_density[atom][shell] -= step;
      const Real numerical_weighted =
          (objective(weighted_plus) - objective(weighted_minus)) / (2.0 * step);
      test::check_close(result.sum_weighted_density_gradient[atom][shell],
                        numerical_weighted, 2e-8,
                        "weighted average weighted density finite difference");

      auto points_plus = input;
      auto points_minus = input;
      points_plus.weighted_points[atom][shell] += step;
      points_minus.weighted_points[atom][shell] -= step;
      const Real numerical_points =
          (objective(points_plus) - objective(points_minus)) / (2.0 * step);
      test::check_close(result.sum_weighted_points_gradient[atom][shell],
                        numerical_points, 2e-8,
                        "weighted average weighted points finite difference");
    }
  }

  auto volume_plus = input;
  auto volume_minus = input;
  volume_plus.volume += step;
  volume_minus.volume -= step;
  const Real numerical_volume =
      (objective(volume_plus) - objective(volume_minus)) / (2.0 * step);
  test::check_close(result.volume_element_gradient, numerical_volume, 2e-8,
                    "weighted average volume finite difference");
}

void denominator_upstream_identity() {
  Fixture input;
  input.upstream_slope.assign(input.density.size(), 0.0);
  for (std::size_t atom = 0; atom < input.density.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.density[atom].size(); ++shell) {
      const Real count = static_cast<Real>(input.points[atom][shell]);
      input.upstream[atom][shell] =
          count - 0.8 * input.weighted_points[atom][shell];
    }
  }
  const auto result = weighted_spherical_average_vjp(
      input.density, input.weighted_density, input.weighted_points,
      input.points, input.volume, input.upstream, input.upstream_slope);
  for (std::size_t atom = 0; atom < input.density.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.density[atom].size(); ++shell) {
      if (input.points[atom][shell] == 0)
        continue;
      const Real count = static_cast<Real>(input.points[atom][shell]);
      const Real weighted_points = input.weighted_points[atom][shell];
      test::check_close(result.sum_density_gradient[atom][shell],
                        1.0 + 0.2 * weighted_points / count, 1e-13,
                        "weighted average identity density gradient");
      test::check_close(result.sum_weighted_density_gradient[atom][shell], -1.0,
                        1e-13,
                        "weighted average identity weighted density gradient");
      test::check_close(result.sum_weighted_points_gradient[atom][shell],
                        0.2 * input.density[atom][shell] / count +
                            0.8 * result.density[atom][shell],
                        1e-13,
                        "weighted average identity weighted points gradient");
    }
  }
  test::check_close(result.volume_element_gradient, 0.0, 0.0,
                    "weighted average identity volume gradient");
}

void invalid_inputs() {
  Fixture input;
  test::check_throws(
      [&] {
        (void)weighted_spherical_average_vjp({}, {}, {}, {}, input.volume, {},
                                             {});
      },
      "empty weighted average input");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.density[0][2] = 1.0;
        (void)weighted_spherical_average_vjp(
            invalid.density, invalid.weighted_density, invalid.weighted_points,
            invalid.points, invalid.volume, invalid.upstream,
            invalid.upstream_slope);
      },
      "empty weighted average shell with nonzero statistic");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.weighted_points[0][0] = 5.0;
        (void)weighted_spherical_average_vjp(
            invalid.density, invalid.weighted_density, invalid.weighted_points,
            invalid.points, invalid.volume, invalid.upstream,
            invalid.upstream_slope);
      },
      "weighted average points exceed shell count");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.upstream_slope[0] = std::numeric_limits<Real>::infinity();
        (void)weighted_spherical_average_vjp(
            invalid.density, invalid.weighted_density, invalid.weighted_points,
            invalid.points, invalid.volume, invalid.upstream,
            invalid.upstream_slope);
      },
      "nonfinite weighted average slope upstream");
}

} // namespace

DF_TEST(weighted_average_vjp_forward_and_finite_difference) {
  forward_and_finite_difference();
}
DF_TEST(weighted_average_vjp_denominator_upstream_identity) {
  denominator_upstream_identity();
}
DF_TEST(weighted_average_vjp_rejects_invalid_inputs) { invalid_inputs(); }
