#include "densityforge/ddec6_vjp.hpp"

#include "densityforge/conditioning.hpp"
#include "densityforge/kappa.hpp"
#include "densityforge/reshaping.hpp"
#include "densityforge/weighted_average.hpp"

#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace densityforge;

struct Fixture {
  System system;
  DensityGrid grid;
  PartitionGeometry geometry;
  std::vector<std::vector<Real>> initial_profiles{{1.2, 0.7, 0.4},
                                                  {0.8, 1.4, 0.9}};
  std::vector<Real> reference_charges{0.2, -0.1};
  std::vector<Real> core_population{0.1, 0.1};
  std::vector<std::vector<Real>> first_exp{{0.1, 0.1, 0.1}, {0.1, 0.1, 0.1}};
  std::vector<std::vector<Real>> second_exp{{0.01, 0.01, 0.01},
                                            {0.01, 0.01, 0.01}};
  Real valence_electrons = 2.0;
  Real charge_tolerance = 0.01;
  Real denominator_tolerance = 1e-10;
  std::vector<bool> kappa_schedule{false, false, false, false};
  std::vector<Real> upstream_charges{0.3, -0.8};
  std::vector<std::vector<Real>> upstream_profiles{{0.2, -0.4, 0.7},
                                                   {-0.3, 0.5, 0.1}};

  Fixture() {
    system.Z = {1, 1};
    system.R = {{0.0, 0.0, 0.0}, {0.8, 0.0, 0.0}};
    system.n_core = {0, 0};
    system.total_charge = 0.0;
    grid.rho = {0.4, 1.1, 0.7, 0.5, 0.9, 0.3};
    grid.shape = {6, 1, 1};
    grid.grid_vectors = {{{0.5, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}}};
    grid.volume_element = 0.5;
    geometry.incidences = {{{0, 0}, {1, 1}, {2, 2}, {3, 0}, {4, 1}, {5, 2}},
                           {{0, 2}, {1, 0}, {2, 1}, {3, 2}, {4, 0}, {5, 1}}};
  }
};

struct ForwardResult {
  std::vector<Real> charges;
  std::vector<std::vector<Real>> final_profiles;
  std::vector<std::vector<Real>> radial_density;
  std::size_t kappa_updates = 0;
  std::size_t completed_stages = 0;
};

ForwardResult forward(const Fixture &input) {
  const std::size_t atoms = input.system.size();
  const std::size_t shells = input.initial_profiles.front().size();
  const auto initial = partition_profiles(
      input.system, input.grid, input.geometry, input.initial_profiles, 1.0,
      input.denominator_tolerance, true, false);
  std::vector<std::vector<std::size_t>> counts(
      atoms, std::vector<std::size_t>(shells));
  std::vector<std::vector<Real>> sums(atoms, std::vector<Real>(shells, 0.0));
  for (std::size_t atom = 0; atom < atoms; ++atom) {
    for (std::size_t shell = 0; shell < shells; ++shell) {
      counts[atom][shell] = initial.shells[atom].sum_points[shell];
      sums[atom][shell] = initial.shells[atom].sum_density[shell];
    }
  }
  const auto conditioned = condition_reference_density(
      sums, counts, input.grid.volume_element, input.system.Z,
      input.system.n_core, input.core_population, input.reference_charges,
      input.valence_electrons, input.charge_tolerance);
  std::vector<std::vector<Real>> profiles(atoms);
  std::vector<std::vector<Real>> weights(atoms, std::vector<Real>(shells));
  for (std::size_t atom = 0; atom < atoms; ++atom) {
    for (std::size_t shell = 0; shell < shells; ++shell) {
      weights[atom][shell] =
          static_cast<Real>(counts[atom][shell]) * input.grid.volume_element;
    }
    profiles[atom] =
        monotonic_decay_reshape_qp(conditioned.density[atom], weights[atom])
            .density;
  }

  std::vector<Real> renormalization(atoms, 1.0);
  std::size_t completed = 3;
  ForwardResult result;
  for (bool update_kappa : input.kappa_schedule) {
    const auto partition =
        partition_profiles(input.system, input.grid, input.geometry, profiles,
                           1.0, input.denominator_tolerance, true, false);
    std::vector<std::vector<Real>> sum_density(atoms,
                                               std::vector<Real>(shells));
    std::vector<std::vector<Real>> sum_weighted_density(
        atoms, std::vector<Real>(shells));
    std::vector<std::vector<Real>> sum_weighted_points(
        atoms, std::vector<Real>(shells));
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      for (std::size_t shell = 0; shell < shells; ++shell) {
        counts[atom][shell] = partition.shells[atom].sum_points[shell];
        sum_density[atom][shell] = partition.shells[atom].sum_density[shell];
        sum_weighted_density[atom][shell] =
            partition.shells[atom].sum_weighted_density[shell];
        sum_weighted_points[atom][shell] =
            partition.shells[atom].sum_weighted_points[shell];
        weights[atom][shell] =
            static_cast<Real>(partition.shells[atom].sum_points[shell]) *
            input.grid.volume_element;
      }
    }
    const auto average = weighted_spherical_average(
        sum_density, sum_weighted_density, sum_weighted_points, counts,
        input.grid.volume_element);
    std::vector<Real> raw(atoms);
    Real raw_total = 0.0;
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      raw[atom] = input.grid.volume_element *
                      std::accumulate(sum_density[atom].begin(),
                                      sum_density[atom].end(), 0.0) -
                  input.core_population[atom];
      raw_total += raw[atom];
    }
    result.charges.resize(atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const Real population = input.valence_electrons * raw[atom] / raw_total;
      result.charges[atom] = static_cast<Real>(input.system.Z[atom]) -
                             input.system.n_core[atom] - population;
    }
    result.radial_density = average.density;
    if (update_kappa) {
      ++result.kappa_updates;
      std::vector<Real> population(atoms);
      for (std::size_t atom = 0; atom < atoms; ++atom) {
        population[atom] = input.valence_electrons * raw[atom] / raw_total;
      }
      const auto updated =
          kappa_renormalization(profiles, renormalization, population,
                                average.slope, input.charge_tolerance / 100.0);
      profiles = updated.profile;
      renormalization = updated.renormalization;
    } else {
      ++completed;
      if (completed < 7) {
        for (std::size_t atom = 0; atom < atoms; ++atom) {
          profiles[atom] = tail_exponential_reshape(
                               average.density[atom], input.first_exp[atom],
                               input.second_exp[atom], weights[atom])
                               .density;
        }
      }
    }
  }
  result.final_profiles = profiles;
  result.completed_stages = completed;
  return result;
}

Real objective(const Fixture &input) {
  const auto result = forward(input);
  Real value = 0.0;
  for (std::size_t atom = 0; atom < input.system.size(); ++atom) {
    value += input.upstream_charges[atom] * result.charges[atom];
    for (std::size_t shell = 0; shell < result.final_profiles[atom].size();
         ++shell) {
      value += input.upstream_profiles[atom][shell] *
               result.final_profiles[atom][shell];
    }
  }
  return value;
}

void check_vector_close(const std::vector<Real> &actual,
                        const std::vector<Real> &expected, Real tolerance,
                        const std::string &label) {
  test::check(actual.size() == expected.size(), label + " size");
  for (std::size_t index = 0; index < actual.size(); ++index) {
    test::check_close(actual[index], expected[index], tolerance,
                      label + " index " + std::to_string(index));
  }
}

void check_matrix_close(const std::vector<std::vector<Real>> &actual,
                        const std::vector<std::vector<Real>> &expected,
                        Real tolerance, const std::string &label) {
  test::check(actual.size() == expected.size(), label + " atom size");
  for (std::size_t atom = 0; atom < actual.size(); ++atom) {
    check_vector_close(actual[atom], expected[atom], tolerance,
                       label + " atom " + std::to_string(atom));
  }
}

Ddec6ChainVjpResult reverse(const Fixture &input) {
  return ddec6_stage3_7_vjp(
      input.system, input.grid, input.geometry, input.initial_profiles,
      input.reference_charges, input.core_population, input.first_exp,
      input.second_exp, input.valence_electrons, input.charge_tolerance,
      input.denominator_tolerance, input.kappa_schedule, input.upstream_charges,
      input.upstream_profiles);
}

void forward_equivalence() {
  for (const auto &schedule :
       {std::vector<bool>{false, false, false, false},
        std::vector<bool>{false, true, false, true, false, false}}) {
    Fixture input;
    input.kappa_schedule = schedule;
    const auto expected = forward(input);
    const auto actual = reverse(input);
    check_vector_close(actual.charges, expected.charges, 2e-13,
                       "chain forward charges");
    check_matrix_close(actual.final_profiles, expected.final_profiles, 2e-13,
                       "chain forward profiles");
    check_matrix_close(actual.radial_density, expected.radial_density, 2e-13,
                       "chain forward radial density");
    test::check(actual.completed_stages == 7, "chain completed stages");
    test::check(actual.kappa_updates == expected.kappa_updates,
                "chain kappa update count");
    test::check(actual.derivative_mode == "fixed_branch_ddec6_stage3_7_vjp",
                "chain derivative mode");
  }
}

void finite_difference_checks(const std::vector<bool> &schedule) {
  Fixture input;
  input.kappa_schedule = schedule;
  const auto result = reverse(input);
  constexpr Real step = 1e-6;
  for (std::size_t index = 0; index < input.grid.rho.size(); ++index) {
    auto plus = input;
    auto minus = input;
    plus.grid.rho[index] += step;
    minus.grid.rho[index] -= step;
    const Real numerical = (objective(plus) - objective(minus)) / (2.0 * step);
    test::check_close(result.density_gradient[index], numerical, 2e-7,
                      "chain density finite difference");
  }
  for (std::size_t atom = 0; atom < input.initial_profiles.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.initial_profiles[atom].size();
         ++shell) {
      auto plus = input;
      auto minus = input;
      plus.initial_profiles[atom][shell] += step;
      minus.initial_profiles[atom][shell] -= step;
      const Real numerical =
          (objective(plus) - objective(minus)) / (2.0 * step);
      test::check_close(result.initial_profile_gradient[atom][shell], numerical,
                        2e-7, "chain initial profile finite difference");
    }
  }
  for (std::size_t atom = 0; atom < input.system.size(); ++atom) {
    auto charge_plus = input;
    auto charge_minus = input;
    charge_plus.reference_charges[atom] += step;
    charge_minus.reference_charges[atom] -= step;
    test::check_close(result.reference_charge_gradient[atom],
                      (objective(charge_plus) - objective(charge_minus)) /
                          (2.0 * step),
                      2e-7, "chain reference charge finite difference");

    auto core_plus = input;
    auto core_minus = input;
    core_plus.core_population[atom] += step;
    core_minus.core_population[atom] -= step;
    test::check_close(result.core_population_gradient[atom],
                      (objective(core_plus) - objective(core_minus)) /
                          (2.0 * step),
                      2e-7, "chain core population finite difference");

    for (std::size_t shell = 0; shell < input.first_exp[atom].size(); ++shell) {
      auto first_plus = input;
      auto first_minus = input;
      first_plus.first_exp[atom][shell] += step;
      first_minus.first_exp[atom][shell] -= step;
      test::check_close(result.first_exp_gradient[atom][shell],
                        (objective(first_plus) - objective(first_minus)) /
                            (2.0 * step),
                        2e-7, "chain first exponent finite difference");

      auto second_plus = input;
      auto second_minus = input;
      second_plus.second_exp[atom][shell] += step;
      second_minus.second_exp[atom][shell] -= step;
      test::check_close(result.second_exp_gradient[atom][shell],
                        (objective(second_plus) - objective(second_minus)) /
                            (2.0 * step),
                        2e-7, "chain second exponent finite difference");
    }
  }
  auto valence_plus = input;
  auto valence_minus = input;
  valence_plus.valence_electrons += step;
  valence_minus.valence_electrons -= step;
  test::check_close(result.valence_electron_gradient,
                    (objective(valence_plus) - objective(valence_minus)) /
                        (2.0 * step),
                    2e-7, "chain valence electron finite difference");
}

void conservation_and_scale_invariance() {
  Fixture input;
  input.upstream_charges = {1.0, 1.0};
  input.upstream_profiles = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  const auto result = reverse(input);
  for (Real value : result.density_gradient)
    test::check_close(value, 0.0, 2e-12, "chain conserved density gradient");
  for (const auto &row : result.initial_profile_gradient) {
    for (Real value : row)
      test::check_close(value, 0.0, 2e-12, "chain conserved profile gradient");
  }
  for (Real value : result.reference_charge_gradient)
    test::check_close(value, 0.0, 2e-12, "chain conserved reference gradient");
  for (Real value : result.core_population_gradient)
    test::check_close(value, 0.0, 2e-12, "chain conserved core gradient");
  test::check_close(result.valence_electron_gradient, -1.0, 2e-12,
                    "chain conserved valence gradient");
  for (const auto &row : result.first_exp_gradient) {
    for (Real value : row)
      test::check_close(value, 0.0, 2e-12,
                        "chain conserved first exponent gradient");
  }
  for (const auto &row : result.second_exp_gradient) {
    for (Real value : row)
      test::check_close(value, 0.0, 2e-12,
                        "chain conserved second exponent gradient");
  }

  Fixture scaled = input;
  for (auto &row : scaled.initial_profiles)
    for (Real &value : row)
      value *= 3.0;
  const auto scaled_result = reverse(scaled);
  check_vector_close(scaled_result.charges, result.charges, 2e-13,
                     "chain profile scale invariant charges");
  Real directional = 0.0;
  for (std::size_t atom = 0; atom < input.initial_profiles.size(); ++atom) {
    for (std::size_t shell = 0; shell < input.initial_profiles[atom].size();
         ++shell) {
      directional += result.initial_profile_gradient[atom][shell] *
                     input.initial_profiles[atom][shell];
    }
  }
  test::check_close(directional, 0.0, 2e-12,
                    "chain profile scale directional derivative");
}

void invalid_inputs() {
  Fixture input;
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.kappa_schedule = {false, false, false};
        (void)reverse(invalid);
      },
      "chain rejects incomplete schedule");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.kappa_schedule = {true, false, false, false};
        (void)reverse(invalid);
      },
      "chain rejects schedule starting with kappa");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.kappa_schedule = {false, false, false, true};
        (void)reverse(invalid);
      },
      "chain rejects schedule ending with kappa");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.grid.rho[0] = 0.0;
        (void)reverse(invalid);
      },
      "chain rejects zero density");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.initial_profiles[0][0] = 0.0;
        (void)reverse(invalid);
      },
      "chain rejects zero initial profile");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.upstream_charges[0] = std::numeric_limits<Real>::infinity();
        (void)reverse(invalid);
      },
      "chain rejects nonfinite upstream");
  test::check_throws(
      [&] {
        auto invalid = input;
        invalid.geometry.incidences[0].erase(
            std::remove_if(invalid.geometry.incidences[0].begin(),
                           invalid.geometry.incidences[0].end(),
                           [](const PartitionIncidence &incidence) {
                             return incidence.shell == 2;
                           }),
            invalid.geometry.incidences[0].end());
        (void)reverse(invalid);
      },
      "chain rejects empty reshape shell");
}

} // namespace

DF_TEST(ddec6_chain_vjp_forward_equivalence) { forward_equivalence(); }
DF_TEST(ddec6_chain_vjp_finite_difference_no_kappa) {
  finite_difference_checks({false, false, false, false});
}
DF_TEST(ddec6_chain_vjp_finite_difference_with_kappa) {
  finite_difference_checks({false, true, false, true, false, false});
}
DF_TEST(ddec6_chain_vjp_conservation_and_scale_invariance) {
  conservation_and_scale_invariance();
}
DF_TEST(ddec6_chain_vjp_rejects_invalid_inputs) { invalid_inputs(); }
