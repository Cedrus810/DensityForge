#pragma once

#include "densityforge/cube.hpp"
#include "densityforge/reference.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace densityforge {

struct PotcarEntry {
  int atomic_number = 0;
  Real valence_electrons = 0.0;
  std::string symbol;
};

struct VaspDensityData {
  CubeData cube;
  std::vector<std::string> symbols;
  std::vector<int> counts;
  std::vector<Real> raw_density;
  Real cell_volume_bohr3 = 0.0;
};

[[nodiscard]] std::vector<PotcarEntry> read_potcar(const std::filesystem::path& path);

[[nodiscard]] VaspDensityData read_vasp_density(const std::filesystem::path& path,
                                               Real max_electrons_per_pixel = -1.0,
                                               const std::vector<std::string>* symbol_override = nullptr);

[[nodiscard]] CubeData load_vasp_directory(const std::filesystem::path& directory,
                                           const ReferenceLibrary& reference,
                                           Real total_charge = 0.0);

}  // namespace densityforge
