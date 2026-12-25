#include "test_framework.hpp"

#include "densityforge/reference.hpp"

#include <filesystem>
#include <fstream>

using namespace densityforge;

DF_TEST(reference_loader_synthetic) {
  const auto directory = std::filesystem::temp_directory_path() / "densityforge_test_ref";
  std::filesystem::create_directories(directory);
  const auto path = directory / "c2_001_001_001_500_100.txt";
  {
    std::ofstream out(path);
    out << "atomic number = 1\n"
        << "effective nuclear charge = 1\n"
        << "electron count = 1\n"
        << "net charge = 0\n"
        << "cutoff radius (picometer) = 500\n"
        << "number of shells = 100\n"
        << "density in atomic units:\n";
    for (int i = 0; i < 100; ++i) {
      out << "0.001\n";
    }
  }
  const auto library = load_chargemol_reference(directory);
  test::check(library.profiles.size() == 1, "reference profile count");
  test::check(library.has(1, 0), "neutral hydrogen profile missing");
  const auto& profile = library.at(1, 0);
  test::check(profile.shell_density.size() == 100, "reference shell count");
  test::check_close(profile.cutoff_bohr, 9.448629943, 1e-8, "reference cutoff");
  test::check(library.weight(1, 0.0, 0.0) > 0.0, "reference cusp weight");
  test::check_close(library.weight(1, 0.0, profile.cutoff_bohr), 0.0, 0.0,
                    "reference cutoff weight");
  test::check(!library.source_digest.empty(), "reference digest missing");
  std::filesystem::remove_all(directory);
}

DF_TEST(reference_profile_preprocessing_normalizes_and_monotonizes) {
  const auto directory = std::filesystem::temp_directory_path() / "densityforge_test_ref_edges";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const auto path = directory / "c2_001_001_001_500_004.txt";
  {
    std::ofstream out(path);
    out << "atomic number = 1\n"
        << "effective nuclear charge = 1\n"
        << "electron count = 1\n"
        << "net charge = 0\n"
        << "cutoff radius (picometer) = 500\n"
        << "number of shells = 4\n"
        << "density in atomic units:\n"
        << "0.01\n0.5\n0.2\n0.1\n";
  }
  const auto library = load_chargemol_reference(directory, {500, 4});
  const auto& profile = library.at(1, 0);
  const Real pi = 3.14159265358979323846;
  const Real dr = profile.shell_width();
  Real integral = 0.0;
  for (std::size_t k = 0; k < profile.shell_density.size(); ++k) {
    const Real outer = static_cast<Real>(k + 1);
    const Real inner = static_cast<Real>(k);
    const Real volume = (4.0 * pi / 3.0) * (outer * outer * outer - inner * inner * inner) *
                        dr * dr * dr;
    integral += profile.shell_density[k] * volume;
    test::check(profile.shell_density[k] >= 1e-16, "reference density lower bound");
    if (k > 0) {
      test::check(profile.shell_density[k] <= profile.shell_density[k - 1] + 1e-12,
                  "reference profile monotonicity");
    }
  }
  test::check_close(integral, 1.0, 1e-10, "reference profile electron normalization");
  test::check(profile.shell_density[0] > 0.0, "reference cusp shell must be positive");
  std::filesystem::remove_all(directory);
}

DF_TEST(core_reconstruction_synthetic) {
  const auto directory = std::filesystem::temp_directory_path() / "densityforge_test_core_ref";
  std::filesystem::create_directories(directory);
  {
    std::ofstream out(directory / "c2_001_001_001_500_100.txt");
    out << "atomic number = 1\n"
        << "effective nuclear charge = 1\n"
        << "electron count = 1\n"
        << "net charge = 0\n"
        << "cutoff radius (picometer) = 500\n"
        << "number of shells = 100\n"
        << "density in atomic units:\n";
    for (int i = 0; i < 100; ++i) out << "0.001\n";
  }
  {
    std::ofstream out(directory / "c2_008_008_008_500_100.txt");
    out << "atomic number = 8\n"
        << "effective nuclear charge = 8\n"
        << "electron count = 8\n"
        << "net charge = 0\n"
        << "cutoff radius (picometer) = 500\n"
        << "number of shells = 100\n"
        << "density in atomic units:\n";
    for (int i = 0; i < 100; ++i) out << "0.008\n";
  }
  {
    std::ofstream out(directory / "core_008_008_002_500_100.txt");
    out << "atomic number = 8\n"
        << "effective nuclear charge = 8\n"
        << "electron count = 2\n"
        << "net charge = 6\n"
        << "cutoff radius (picometer) = 500\n"
        << "number of shells = 100\n"
        << "density in atomic units:\n";
    for (int i = 0; i < 100; ++i) out << "0.002\n";
  }
  const auto library = load_chargemol_reference(directory);
  test::check(library.core_profiles.count({8, 2}) == 1, "core profile missing");

  System system;
  system.Z = {8};
  system.R = {{0.0, 0.0, 0.0}};
  system.n_core = {2};
  system.density_kind = DensityKind::PseudoValence;
  DensityGrid grid;
  grid.shape = {2, 2, 2};
  grid.rho.assign(8, 0.0);
  grid.grid_vectors = {{{0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}, {0.0, 0.0, 0.5}}};
  grid.volume_element = 0.125;
  grid.rho[0] = -0.01;
  grid.rho[7] = -0.02;
  auto clamped_grid = grid;
  for (Real& value : clamped_grid.rho) {
    value = std::max(value, 0.0);
  }
  auto clamped_system = system;

  const auto reconstruction = reconstruct_core_density(system, grid, library);
  const auto clamped_reconstruction =
      reconstruct_core_density(clamped_system, clamped_grid, library);
  test::check(reconstruction.added_electrons > 0.0, "core reconstruction added no density");
  test::check(system.density_kind == DensityKind::Reconstructed,
              "density kind not updated after reconstruction");
  test::check_close(reconstruction.added_electrons,
                    clamped_reconstruction.added_electrons, 1e-12,
                    "core reconstruction depended on negative input density");
  for (std::size_t i = 0; i < grid.rho.size(); ++i) {
    test::check_close(grid.rho[i], clamped_grid.rho[i], 1e-12,
                      "core reconstruction did not clamp negative density first");
  }
  std::filesystem::remove_all(directory);
}

DF_TEST(reference_charge_interpolation) {
  ReferenceLibrary library;
  for (int charge : {0, 1}) {
    RadialProfile profile;
    profile.atomic_number = 1;
    profile.charge = charge;
    profile.electron_count = 1 - charge;
    profile.cutoff_bohr = 10.0;
    profile.shell_density.assign(10, charge == 0 ? 1.0 : 3.0);
    library.profiles[{1, charge}] = std::move(profile);
  }
  test::check_close(library.weight(1, 0.5, 0.0), 2.0, 1e-12,
                    "fractional charge interpolation");
  test::check_close(library.weight(1, -1.0, 0.0), 2.0, 1e-12,
                    "low charge extrapolation");
}

DF_TEST(reference_fractional_charge_electron_count) {
  ReferenceLibrary library;
  for (int charge : {-1, 0, 1}) {
    RadialProfile profile;
    profile.atomic_number = 1;
    profile.charge = charge;
    profile.electron_count = 1 - charge;
    profile.cutoff_bohr = 10.0;
    profile.raw_shell_density.assign(10, 0.1);
    profile.shell_density = profile.raw_shell_density;
    library.profiles[{1, charge}] = std::move(profile);
  }

  const auto density = reference_density_for_charge(library, 1, -0.5);
  const Real dr = 10.0 / static_cast<Real>(density.size());
  const Real pi = 3.14159265358979323846;
  Real integral = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    const Real outer = static_cast<Real>(k + 1);
    const Real inner = static_cast<Real>(k);
    integral += density[k] * (4.0 * pi / 3.0) *
                (outer * outer * outer - inner * inner * inner) * dr * dr * dr;
  }
  test::check_close(integral, 1.5, 1e-10,
                    "fractional charge electron count");
}
