#include "densityforge/cube.hpp"

#include "densityforge/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>

namespace densityforge {
namespace {

std::size_t checked_product(const std::array<std::size_t, 3>& shape) {
  std::size_t value = 1;
  for (std::size_t n : shape) {
    if (n != 0 && value > std::numeric_limits<std::size_t>::max() / n) {
      throw Error("grid shape overflows size_t");
    }
    value *= n;
  }
  return value;
}

}  // namespace

CubeData read_cube(const std::filesystem::path& path, const CubeReadOptions& options) {
  std::ifstream input(path);
  if (!input) {
    throw Error("cannot open CUBE file: " + path.string());
  }

  std::string line;
  std::getline(input, line);
  std::getline(input, line);

  int natoms = 0;
  Vec3 origin{};
  if (!(input >> natoms >> origin[0] >> origin[1] >> origin[2]) || natoms <= 0) {
    throw Error("invalid CUBE atom/origin header");
  }

  DensityGrid grid;
  grid.origin = origin;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    int count = 0;
    if (!(input >> count >> grid.grid_vectors[axis][0] >> grid.grid_vectors[axis][1] >>
          grid.grid_vectors[axis][2]) ||
        count <= 0) {
      throw Error("invalid CUBE grid vector header");
    }
    grid.shape[axis] = static_cast<std::size_t>(count);
  }

  System system;
  system.total_charge = options.total_charge;
  system.pbc = {options.periodic, options.periodic, options.periodic};
  if (options.cell.has_value()) {
    system.cell = options.cell;
  } else if (options.periodic && options.infer_cell_from_grid) {
    Mat3 cell{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      cell[axis] = scale(grid.grid_vectors[axis], static_cast<Real>(grid.shape[axis]));
    }
    system.cell = cell;
  }
  system.Z.reserve(static_cast<std::size_t>(natoms));
  system.R.reserve(static_cast<std::size_t>(natoms));
  for (int atom = 0; atom < natoms; ++atom) {
    int z = 0;
    Real formal_charge = 0.0;
    Vec3 position{};
    if (!(input >> z >> formal_charge >> position[0] >> position[1] >> position[2])) {
      throw Error("invalid CUBE atom line");
    }
    system.Z.push_back(z);
    system.R.push_back(position);
  }

  const std::size_t expected = checked_product(grid.shape);
  const std::string density_text((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
  grid.rho.resize(expected);
  std::size_t cursor = 0;
  auto whitespace = [](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  };
  for (Real& value : grid.rho) {
    while (cursor < density_text.size() && whitespace(density_text[cursor])) ++cursor;
    if (cursor >= density_text.size()) {
      throw Error("CUBE density has fewer values than grid shape");
    }
    const std::size_t begin = cursor;
    while (cursor < density_text.size() && !whitespace(density_text[cursor])) ++cursor;
    std::string token = density_text.substr(begin, cursor - begin);
    std::replace(token.begin(), token.end(), 'D', 'E');
    std::replace(token.begin(), token.end(), 'd', 'e');
    const char* token_begin = token.data();
    const char* token_end = token.data() + token.size();
    if (token_begin != token_end && *token_begin == '+') ++token_begin;
    const auto parsed = std::from_chars(token_begin, token_end, value,
                                        std::chars_format::general);
    if (parsed.ec != std::errc{} || parsed.ptr != token_end) {
      throw Error("invalid numeric value in CUBE density");
    }
  }
  while (cursor < density_text.size() && whitespace(density_text[cursor])) ++cursor;
  if (cursor != density_text.size()) {
    throw Error("CUBE density has more values than grid shape");
  }

  grid.volume_element = std::abs(determinant(grid.grid_vectors));
  grid.representation = "all-electron";
  grid.metadata["source_format"] = "gaussian_cube";
  grid.metadata["source_path"] = path.string();
  grid.metadata["length_unit"] = "bohr";
  grid.metadata["density_unit"] = "e/bohr^3";
  system.provenance["source_format"] = "gaussian_cube";
  system.provenance["source_path"] = path.string();

  system.validate();
  grid.validate();
  return {std::move(system), std::move(grid)};
}

}  // namespace densityforge
