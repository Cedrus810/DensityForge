#include "test_framework.hpp"

#include "densityforge/cube.hpp"

#include <filesystem>
#include <fstream>

using namespace densityforge;

DF_TEST(cube_reader_synthetic) {
  const auto path = std::filesystem::temp_directory_path() / "densityforge_test_cube.cube";
  {
    std::ofstream out(path);
    out << "synthetic cube\n"
        << "unit test\n"
        << "1 0.0 0.0 0.0\n"
        << "2 1.0 0.0 0.0\n"
        << "2 0.0 1.0 0.0\n"
        << "2 0.0 0.0 1.0\n"
        << "1 0.0 0.0 0.0 0.0\n"
        << "1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0\n";
  }
  const auto cube = read_cube(path);
  test::check(cube.system.size() == 1, "cube atom count");
  test::check(cube.system.Z[0] == 1, "cube atomic number");
  test::check(cube.grid.rho.size() == 8, "cube grid size");
  test::check_close(cube.grid.volume_element, 1.0, 1e-12, "cube volume");
  test::check_close(cube.grid.integrate(), 36.0, 1e-12, "cube integral");
  std::filesystem::remove(path);
}

DF_TEST(cube_reader_rejects_short_density) {
  const auto path = std::filesystem::temp_directory_path() / "densityforge_bad_cube.cube";
  {
    std::ofstream out(path);
    out << "bad cube\n"
        << "unit test\n"
        << "1 0.0 0.0 0.0\n"
        << "2 1.0 0.0 0.0\n"
        << "2 0.0 1.0 0.0\n"
        << "2 0.0 0.0 1.0\n"
        << "1 0.0 0.0 0.0 0.0\n"
        << "1.0 2.0\n";
  }
  test::check_throws([&] { (void)read_cube(path); }, "short cube should fail");
  std::filesystem::remove(path);
}
