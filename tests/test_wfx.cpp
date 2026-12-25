#include "test_framework.hpp"

#include "densityforge/wfx.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>

using namespace densityforge;

DF_TEST(wfx_synthetic_hydrogen_density_integral) {
  const auto directory = std::filesystem::temp_directory_path() / "densityforge_test_wfx";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const auto path = directory / "hydrogen.wfx";
  const Real pi = 3.14159265358979323846;
  const Real normalization = std::pow(2.0 / pi, 0.75);
  {
    std::ofstream output(path);
    output << "<Title>\nSynthetic hydrogen\n</Title>\n"
           << "<Keywords>\nGTO\n</Keywords>\n"
           << "<Number of Nuclei>\n1\n</Number of Nuclei>\n"
           << "<Number of Occupied Molecular Orbitals>\n1\n</Number of Occupied Molecular Orbitals>\n"
           << "<Net Charge>\n0\n</Net Charge>\n"
           << "<Number of Electrons>\n1\n</Number of Electrons>\n"
           << "<Number of Core Electrons>\n0\n</Number of Core Electrons>\n"
           << "<Atomic Numbers>\n1\n</Atomic Numbers>\n"
           << "<Nuclear Charges>\n1\n</Nuclear Charges>\n"
           << "<Nuclear Cartesian Coordinates>\n0 0 0\n</Nuclear Cartesian Coordinates>\n"
           << "<Number of Primitives>\n1\n</Number of Primitives>\n"
           << "<Primitive Centers>\n1\n</Primitive Centers>\n"
           << "<Primitive Types>\n1\n</Primitive Types>\n"
           << "<Primitive Exponents>\n1\n</Primitive Exponents>\n"
           << "<Molecular Orbital Occupation Numbers>\n1\n</Molecular Orbital Occupation Numbers>\n"
           << "<Molecular Orbital Spin Types>\nAlpha\n</Molecular Orbital Spin Types>\n"
           << "<Molecular Orbital Primitive Coefficients>\n"
           << "<MO Number>\n1\n</MO Number>\n"
           << normalization << "\n"
           << "</Molecular Orbital Primitive Coefficients>\n";
  }

  auto wfx = read_wfx(path);
  test::check(wfx.system.Z == std::vector<int>{1}, "WFX atomic number parsing");
  test::check_close(wfx.system.total_charge, 0.0, 0.0, "WFX net charge parsing");
  test::check(wfx.primitives.size() == 1, "WFX primitive count");
  test::check(wfx.orbitals.size() == 1, "WFX orbital count");
  WfxGridOptions options;
  options.spacing = 0.25;
  options.padding = 4.0;
  const auto grid = wfx_density_grid(wfx, options);
  test::check_close(grid.integrate(), 1.0, 2e-3, "WFX synthetic density integral");
  test::check(grid.expected_electrons == 1.0, "WFX expected electron metadata");
  std::filesystem::remove_all(directory);
}
