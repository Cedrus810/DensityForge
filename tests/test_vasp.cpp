#include "test_framework.hpp"

#include "densityforge/vasp.hpp"

#include <filesystem>
#include <fstream>

using namespace densityforge;

DF_TEST(vasp_density_reader_explicit_and_legacy_headers) {
  const auto directory = std::filesystem::temp_directory_path() / "densityforge_test_vasp";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const auto modern = directory / "CHGCAR_modern";
  const auto legacy = directory / "CHGCAR_legacy";
  {
    std::ofstream out(modern);
    out << "modern\n1.0\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n"
           "0 0 0\n0.5 0.5 0.5\n2 2 2\n1 1 1 1 1 1 1 1\n";
  }
  {
    std::ofstream out(legacy);
    out << "legacy\n1.0\n2 0 0\n0 2 0\n0 0 2\n1 1\nDirect\n"
           "0 0 0\n0.5 0.5 0.5\n2 2 2\n1 1 1 1 1 1 1 1\n";
  }
  const auto modern_data = read_vasp_density(modern);
  test::check(modern_data.cube.system.Z == std::vector<int>{11, 17},
              "VASP modern element parsing");
  test::check(modern_data.cube.grid.shape == std::array<std::size_t, 3>{2, 2, 2},
              "VASP grid shape parsing");
  test::check_close(modern_data.cube.grid.integrate(), 1.0, 1e-12,
                    "VASP raw density normalization");
  std::vector<std::string> symbols{"Na", "Cl"};
  const auto legacy_data = read_vasp_density(legacy, -1.0, &symbols);
  test::check(legacy_data.cube.system.Z == std::vector<int>{11, 17},
              "VASP legacy POTCAR symbol override");
  std::filesystem::remove_all(directory);
}

DF_TEST(vasp_potcar_reader_extracts_valence_electrons) {
  const auto path = std::filesystem::temp_directory_path() / "densityforge_test_POTCAR";
  {
    std::ofstream out(path);
    out << "PAW Na\nVRHFIN =Na: s1p0\nZVAL = 1.000\nEnd of Dataset\n"
           "PAW Cl\nVRHFIN =Cl: s2p5\nZVAL = 7.000\nEnd of Dataset\n";
  }
  const auto entries = read_potcar(path);
  test::check(entries.size() == 2, "POTCAR dataset count");
  test::check(entries[0].atomic_number == 11, "POTCAR sodium atomic number");
  test::check_close(entries[0].valence_electrons, 1.0, 0.0, "POTCAR sodium ZVAL");
  test::check(entries[1].atomic_number == 17, "POTCAR chlorine atomic number");
  test::check_close(entries[1].valence_electrons, 7.0, 0.0, "POTCAR chlorine ZVAL");
  std::filesystem::remove(path);
}
