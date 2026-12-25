#pragma once

#include "densityforge/types.hpp"

#include <filesystem>

namespace densityforge {

struct CubeReadOptions {
  Real total_charge = 0.0;
  bool periodic = false;
  bool infer_cell_from_grid = false;
  std::optional<Mat3> cell;
};

struct CubeData {
  System system;
  DensityGrid grid;
};

[[nodiscard]] CubeData read_cube(const std::filesystem::path& path,
                                 const CubeReadOptions& options = {});

}  // namespace densityforge
