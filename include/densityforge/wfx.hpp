#pragma once

#include "densityforge/types.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <vector>

namespace densityforge {

struct WfxPrimitive {
  std::size_t center = 0;
  std::array<int, 3> powers{0, 0, 0};
  Real exponent = 0.0;
};

enum class WfxSpinType { Alpha, Beta, ClosedShell };

struct WfxOrbital {
  Real occupation = 0.0;
  WfxSpinType spin = WfxSpinType::ClosedShell;
  std::vector<Real> coefficients;
  std::vector<std::size_t> nonzero_primitives;
};

struct WfxData {
  System system;
  std::vector<WfxPrimitive> primitives;
  std::vector<WfxOrbital> orbitals;
  Real declared_electrons = 0.0;
  std::map<std::string, std::string> provenance;
};

struct WfxGridOptions {
  Real spacing = 0.1;
  Real padding = 6.0;
  Real core_alpha_cutoff = -1.0;
  int threads = 1;
};

[[nodiscard]] WfxData read_wfx(const std::filesystem::path& path);

[[nodiscard]] DensityGrid wfx_density_grid(WfxData& wfx,
                                          const WfxGridOptions& options = {});

}  // namespace densityforge
