#include "densityforge/vasp.hpp"

#include "densityforge/geometry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <sstream>
#include <string>

namespace densityforge {
namespace {

constexpr Real kBohrPerAngstrom = 1.8897259886;

const std::array<const char*, 119> kElementSymbols = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
    "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc",
    "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr",
    "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
    "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::string lowercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

std::string normalize_symbol(std::string symbol) {
  symbol = trim(symbol);
  if (symbol.empty()) return symbol;
  symbol[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(symbol[0])));
  for (std::size_t i = 1; i < symbol.size(); ++i) {
    symbol[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(symbol[i])));
  }
  return symbol;
}

int atomic_number_from_symbol(const std::string& symbol) {
  const std::string normalized = normalize_symbol(symbol);
  for (int atomic_number = 1; atomic_number < static_cast<int>(kElementSymbols.size());
       ++atomic_number) {
    if (normalized == kElementSymbols[atomic_number]) return atomic_number;
  }
  throw Error("unknown VASP element symbol: " + symbol);
}

std::vector<Real> parse_reals(const std::string& line) {
  std::istringstream input(line);
  std::vector<Real> values;
  Real value = 0.0;
  while (input >> value) values.push_back(value);
  return values;
}

std::vector<int> parse_ints(const std::string& line) {
  std::istringstream input(line);
  std::vector<int> values;
  int value = 0;
  while (input >> value) values.push_back(value);
  return values;
}

bool same_geometry(const VaspDensityData& left, const VaspDensityData& right) {
  if (left.cube.grid.shape != right.cube.grid.shape) return false;
  if (left.cube.system.size() != right.cube.system.size()) return false;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    for (std::size_t component = 0; component < 3; ++component) {
      if (std::abs(left.cube.system.cell->at(axis)[component] -
                   right.cube.system.cell->at(axis)[component]) > 1e-8 ||
          std::abs(left.cube.grid.grid_vectors[axis][component] -
                   right.cube.grid.grid_vectors[axis][component]) > 1e-8) {
        return false;
      }
    }
  }
  for (std::size_t atom = 0; atom < left.cube.system.size(); ++atom) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (std::abs(left.cube.system.R[atom][axis] - right.cube.system.R[atom][axis]) > 1e-8) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

std::vector<PotcarEntry> read_potcar(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw Error("cannot open POTCAR: " + path.string());
  std::vector<PotcarEntry> entries;
  std::string line;
  std::vector<std::string> dataset;
  auto consume = [&]() {
    if (dataset.empty()) return;
    const std::string text = dataset.front() + "\n" + [&] {
      std::string joined;
      for (std::size_t i = 1; i < dataset.size(); ++i) joined += dataset[i] + "\n";
      return joined;
    }();
    std::smatch match;
    PotcarEntry entry;
    if (std::regex_search(text, match, std::regex(R"(VRHFIN\s*=\s*([A-Za-z]+)\s*:)"))) {
      entry.symbol = normalize_symbol(match[1].str());
    } else if (std::regex_search(text, match, std::regex(R"(TITEL\s*=\s*(?:PAW\s+)?([A-Za-z]+))"))) {
      entry.symbol = normalize_symbol(match[1].str());
    } else {
      throw Error("POTCAR dataset missing element symbol");
    }
    if (!std::regex_search(text, match, std::regex(R"(ZVAL\s*=\s*([0-9Ee+\-.]+))"))) {
      throw Error("POTCAR dataset missing ZVAL");
    }
    entry.atomic_number = atomic_number_from_symbol(entry.symbol);
    entry.valence_electrons = std::stod(match[1].str());
    entries.push_back(std::move(entry));
    dataset.clear();
  };
  while (std::getline(input, line)) {
    if (line.find("End of Dataset") != std::string::npos) {
      consume();
    } else {
      dataset.push_back(line);
    }
  }
  consume();
  if (entries.empty()) throw Error("POTCAR contains no datasets");
  return entries;
}

VaspDensityData read_vasp_density(const std::filesystem::path& path,
                                  Real max_electrons_per_pixel,
                                  const std::vector<std::string>* symbol_override) {
  std::ifstream input(path);
  if (!input) throw Error("cannot open VASP density file: " + path.string());
  std::string line;
  std::getline(input, line);
  if (!std::getline(input, line)) throw Error("invalid VASP density header");
  const Real lattice_scale = std::stod(trim(line));
  Mat3 lattice{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (!std::getline(input, line)) throw Error("missing VASP lattice vector");
    const auto values = parse_reals(line);
    if (values.size() != 3) throw Error("invalid VASP lattice vector");
    for (std::size_t component = 0; component < 3; ++component) {
      lattice[axis][component] = values[component] * lattice_scale * kBohrPerAngstrom;
    }
  }
  std::vector<std::string> symbols;
  if (!std::getline(input, line)) throw Error("missing VASP element/count line");
  auto counts = parse_ints(line);
  const bool has_letters = line.find_first_of(
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != std::string::npos;
  if (counts.empty() || has_letters) {
    std::istringstream symbol_stream(line);
    std::string symbol;
    while (symbol_stream >> symbol) symbols.push_back(normalize_symbol(symbol));
    if (!std::getline(input, line)) throw Error("missing VASP atom-count line");
    counts = parse_ints(line);
  } else if (symbol_override != nullptr) {
    symbols = *symbol_override;
    for (std::string& symbol : symbols) symbol = normalize_symbol(symbol);
  } else {
    throw Error("VASP density file has no element line and no POTCAR override was supplied");
  }
  if (symbols.size() != counts.size() || symbols.empty()) {
    throw Error("VASP element/count mismatch");
  }
  if (!std::getline(input, line)) throw Error("missing VASP coordinate mode");
  const std::string mode = lowercase(trim(line));
  std::size_t natoms = 0;
  for (int count : counts) natoms += static_cast<std::size_t>(count);
  std::vector<Vec3> fractional(natoms);
  std::vector<Vec3> cartesian(natoms);
  for (std::size_t atom = 0; atom < natoms; ++atom) {
    if (!std::getline(input, line)) throw Error("missing VASP atomic coordinate");
    const auto values = parse_reals(line);
    if (values.size() != 3) throw Error("invalid VASP atomic coordinate");
    fractional[atom] = {values[0], values[1], values[2]};
  }
  do {
    if (!std::getline(input, line)) throw Error("missing VASP grid dimensions");
  } while (trim(line).empty());
  const auto shape_values = parse_ints(line);
  if (shape_values.size() != 3) throw Error("invalid VASP grid dimensions");
  std::array<std::size_t, 3> shape{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (shape_values[axis] <= 0) throw Error("invalid VASP grid dimension");
    shape[axis] = static_cast<std::size_t>(shape_values[axis]);
  }
  const std::size_t point_count = shape[0] * shape[1] * shape[2];
  const std::string density_text((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
  std::vector<Real> raw(point_count);
  std::size_t cursor = 0;
  auto whitespace = [](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  };
  for (Real& value : raw) {
    while (cursor < density_text.size() && whitespace(density_text[cursor])) ++cursor;
    if (cursor >= density_text.size()) {
      throw Error("VASP density has fewer values than grid shape");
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
      throw Error("invalid numeric value in VASP density");
    }
  }

  VaspDensityData result;
  result.symbols = symbols;
  result.counts = counts;
  result.raw_density = raw;
  result.cube.system.cell = lattice;
  result.cube.system.pbc = {true, true, true};
  result.cube.system.Z.reserve(natoms);
  result.cube.system.R.reserve(natoms);
  std::size_t atom = 0;
  for (std::size_t type = 0; type < symbols.size(); ++type) {
    const int atomic_number = atomic_number_from_symbol(symbols[type]);
    for (int count = 0; count < counts[type]; ++count, ++atom) {
      result.cube.system.Z.push_back(atomic_number);
      if (mode == "direct") {
        cartesian[atom] = row_times_matrix(fractional[atom], lattice);
      } else if (mode == "cartesian") {
        cartesian[atom] = densityforge::scale(fractional[atom], kBohrPerAngstrom);
      } else {
        throw Error("unsupported VASP coordinate mode: " + mode);
      }
      result.cube.system.R.push_back(cartesian[atom]);
    }
  }

  result.cube.grid.shape = shape;
  result.cube.grid.origin = {0.0, 0.0, 0.0};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    for (std::size_t component = 0; component < 3; ++component) {
      result.cube.grid.grid_vectors[axis][component] =
          lattice[axis][component] / static_cast<Real>(shape[axis]);
    }
  }
  result.cube.grid.volume_element = std::abs(determinant(result.cube.grid.grid_vectors));
  result.cell_volume_bohr3 = result.cube.grid.volume_element * static_cast<Real>(point_count);
  result.cube.grid.rho.resize(point_count);
  for (std::size_t index = 0; index < point_count; ++index) {
    Real value = std::max(raw[index], 0.0);
    if (max_electrons_per_pixel >= 0.0) {
      value = std::min(value, max_electrons_per_pixel * static_cast<Real>(point_count));
    }
    result.raw_density[index] = value;
    result.cube.grid.rho[index] = value / result.cell_volume_bohr3;
  }
  result.cube.grid.representation = "vasp-density";
  result.cube.grid.metadata["source_format"] = "vasp_density";
  result.cube.grid.metadata["source_path"] = path.string();
  result.cube.system.provenance["source_format"] = "vasp_density";
  result.cube.system.provenance["source_path"] = path.string();
  result.cube.system.validate();
  result.cube.grid.validate();
  return result;
}

CubeData load_vasp_directory(const std::filesystem::path& directory,
                             const ReferenceLibrary& reference,
                             Real total_charge) {
  if (!std::filesystem::is_directory(directory)) {
    throw Error("VASP input directory does not exist: " + directory.string());
  }
  const auto potcar_path = directory / "POTCAR";
  const auto valence_path = std::filesystem::exists(directory / "AECCAR2")
                                ? directory / "AECCAR2"
                                : directory / "CHGCAR";
  const auto core_path = directory / "AECCAR0";
  if (!std::filesystem::exists(potcar_path)) throw Error("VASP directory missing POTCAR");
  if (!std::filesystem::exists(valence_path)) throw Error("VASP directory missing AECCAR2 or CHGCAR");

  const auto potcar = read_potcar(potcar_path);
  std::vector<std::string> potcar_symbols;
  for (const auto& entry : potcar) potcar_symbols.push_back(entry.symbol);
  auto valence = read_vasp_density(valence_path, 0.03, &potcar_symbols);
  if (potcar.size() != valence.symbols.size()) {
    throw Error("POTCAR dataset count differs from VASP element types");
  }
  for (std::size_t type = 0; type < potcar.size(); ++type) {
    if (potcar[type].atomic_number != atomic_number_from_symbol(valence.symbols[type])) {
      throw Error("POTCAR element order differs from VASP density file");
    }
  }

  VaspDensityData core;
  const bool has_core = std::filesystem::exists(core_path);
  if (has_core) {
    core = read_vasp_density(core_path, 30.0, &potcar_symbols);
    if (!same_geometry(valence, core)) {
      throw Error("AECCAR0 and AECCAR2/CHGCAR geometry or grid mismatch");
    }
  }

  CubeData result = std::move(valence.cube);
  result.system.total_charge = total_charge;
  result.system.n_core.reserve(result.system.size());
  std::size_t atom = 0;
  Real expected_electrons = -total_charge;
  for (std::size_t type = 0; type < potcar.size(); ++type) {
    const int core = potcar[type].atomic_number -
                     static_cast<int>(std::lround(potcar[type].valence_electrons));
    for (int count = 0; count < valence.counts[type]; ++count, ++atom) {
      result.system.n_core.push_back(core);
      expected_electrons += result.system.Z[atom];
    }
  }

  if (has_core) {
    std::vector<Real> target_core(result.system.size(), 0.0);
    for (std::size_t i = 0; i < result.system.size(); ++i) {
      target_core[i] = static_cast<Real>(result.system.n_core[i]);
    }
    result.system.density_kind = DensityKind::AllElectron;
    auto core_density = std::move(core.cube.grid.rho);
    const auto correction = correct_core_density(
        result.system, result.grid, reference, core_density, target_core);
    for (std::size_t index = 0; index < result.grid.rho.size(); ++index) {
      result.grid.rho[index] += core_density[index];
    }
    result.system.density_kind = DensityKind::Reconstructed;
    result.system.core_population = correction.added_electrons_per_atom;
    result.system.provenance["core_density_source"] = "AECCAR0";
  } else {
    result.system.density_kind = DensityKind::PseudoValence;
    const auto reconstruction = reconstruct_core_density(result.system, result.grid, reference);
    result.system.provenance["core_density_source"] = "reference_reconstruction";
    result.system.provenance["core_reconstruction_added_electrons"] =
        std::to_string(reconstruction.added_electrons);
  }
  result.grid.representation = "reconstructed-all-electron";
  result.grid.expected_electrons = expected_electrons;
  result.grid.has_expected_electrons = true;
  result.grid.metadata["source_format"] = "vasp_directory";
  result.grid.metadata["source_path"] = directory.string();
  result.system.provenance["source_format"] = "vasp_directory";
  result.system.provenance["source_path"] = directory.string();
  result.system.validate();
  result.grid.validate();
  return result;
}

}  // namespace densityforge
