#pragma once

#include "densityforge/types.hpp"

#include <vector>

namespace densityforge {

enum class MonotonicReshapeMode { ChargemolCompatible, ExactQp };

struct Ddec6Options {
  int max_iterations = 500;
  Real charge_tolerance = 1e-5;
  bool compute_radial = true;
  MonotonicReshapeMode monotonic_reshape_mode = MonotonicReshapeMode::ChargemolCompatible;
  ExecutionBackend backend = ExecutionBackend::Cpu;
};

struct Ddec6StageTrace {
  int iteration = 0;
  std::vector<Real> charges;
  std::vector<Real> reference_charges;
  std::map<std::string, Real> diagnostics;
};

struct Ddec6Result {
  PartitionResult partition;
  std::vector<Real> hirshfeld_charges;
  std::vector<Real> reference_charges_stage1;
  std::vector<Real> reference_charges_stage2;
  std::vector<Ddec6StageTrace> stage_traces;
  std::vector<std::vector<Real>> final_profiles;
};

[[nodiscard]] Ddec6Result ddec6_partition(const System& system, const DensityGrid& grid,
                                          const ReferenceLibrary& reference,
                                          const Ddec6Options& options = {});

}  // namespace densityforge
