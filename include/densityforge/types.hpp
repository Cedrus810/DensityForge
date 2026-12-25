#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace densityforge {

using Real = double;
using Vec3 = std::array<Real, 3>;
using Mat3 = std::array<Vec3, 3>;

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class DensityKind { AllElectron, PseudoValence, Reconstructed };

enum class ExecutionBackend { Cpu, Cuda };

enum class UncoveredDensityPolicy { Error, NormalizeToIntegrated };

struct System {
  std::vector<int> Z;
  std::vector<Vec3> R;
  std::optional<Mat3> cell;
  std::array<bool, 3> pbc{false, false, false};
  Real total_charge = 0.0;
  std::vector<int> n_core;
  std::vector<Real> core_population;
  DensityKind density_kind = DensityKind::AllElectron;
  std::map<std::string, std::string> provenance;

  [[nodiscard]] std::size_t size() const { return Z.size(); }
  void validate() const;
};

struct DensityGrid {
  std::vector<Real> rho;
  Vec3 origin{0.0, 0.0, 0.0};
  Mat3 grid_vectors{};
  std::array<std::size_t, 3> shape{0, 0, 0};
  Real volume_element = 0.0;
  std::string representation = "all-electron";
  Real expected_electrons = 0.0;
  bool has_expected_electrons = false;
  std::map<std::string, std::string> metadata;

  [[nodiscard]] std::size_t size() const { return rho.size(); }
  [[nodiscard]] Vec3 point(std::size_t i, std::size_t j, std::size_t k) const;
  [[nodiscard]] Real integrate() const;
  void validate() const;
};

struct RadialProfile {
  int atomic_number = 0;
  int charge = 0;
  int electron_count = 0;
  Real cutoff_bohr = 0.0;
  std::vector<Real> shell_density;
  std::vector<Real> raw_shell_density;
  std::string source_path;

  [[nodiscard]] Real shell_width() const;
};

struct ReferenceLibrary {
  std::map<std::pair<int, int>, RadialProfile> profiles;
  std::map<std::pair<int, int>, RadialProfile> core_profiles;
  std::string source_digest;

  [[nodiscard]] bool has(int atomic_number, int charge) const;
  [[nodiscard]] const RadialProfile& at(int atomic_number, int charge) const;
  [[nodiscard]] std::vector<int> charges_for(int atomic_number) const;
  [[nodiscard]] Real weight(int atomic_number, Real charge, Real radius) const;
};

struct PartitionResult {
  std::vector<Real> charges;
  std::vector<Real> populations;
  std::vector<std::vector<Real>> radial_density;
  std::map<std::string, Real> diagnostics;
  std::map<std::string, std::string> provenance;
};

struct StockholderOptions {
  Real localized_power = 1.0;
  std::vector<Real> reference_charges;
  bool compute_radial = true;
  UncoveredDensityPolicy uncovered_policy = UncoveredDensityPolicy::Error;
  Real uncovered_tolerance = 1e-10;
  Real negative_density_integral_tolerance = 1e-3;
  std::optional<Real> target_electrons;
  ExecutionBackend backend = ExecutionBackend::Cpu;
};

[[nodiscard]] PartitionResult stockholder_partition(const System& system,
                                                    const DensityGrid& grid,
                                                    const ReferenceLibrary& reference,
                                                    const StockholderOptions& options);

}  // namespace densityforge
