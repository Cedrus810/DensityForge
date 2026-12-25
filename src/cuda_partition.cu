#include "densityforge/stockholder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace densityforge {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw Error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) {
    if (count > 0) {
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
                 "cudaMalloc");
    }
  }
  ~DeviceBuffer() {
    if (data_ != nullptr) cudaFree(data_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  [[nodiscard]] T* data() const { return data_; }

 private:
  T* data_ = nullptr;
};

template <typename T>
std::unique_ptr<DeviceBuffer<T>> make_buffer(std::size_t count) {
  return std::make_unique<DeviceBuffer<T>>(count);
}

Real raised_weight(Real weight, Real power) {
  if (power == 1.0) return weight;
  if (power == 4.0) {
    const Real squared = weight * weight;
    return squared * squared;
  }
  return std::pow(weight, power);
}

__global__ void build_denominator_kernel(const std::size_t* grid_offsets,
                                         const std::size_t* grid_incidences,
                                         const std::size_t* incidence_atom,
                                         const std::size_t* incidence_shell,
                                         const Real* profiles,
                                         std::size_t nshells,
                                         std::size_t grid_size,
                                         Real* denominator,
                                         const Real* rho,
                                         Real denominator_tolerance,
                                         Real volume_element,
                                         Real* fraction_sum,
                                         Real* uncovered_integral,
                                          unsigned long long* uncovered_points,
                                          bool compute_fraction_sum) {
  const std::size_t grid_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (grid_index >= grid_size) return;
  Real value = 0.0;
  for (std::size_t position = grid_offsets[grid_index];
       position < grid_offsets[grid_index + 1]; ++position) {
    const std::size_t incidence = grid_incidences[position];
    value += profiles[incidence_atom[incidence] * nshells + incidence_shell[incidence]];
  }
  denominator[grid_index] = value;
  if (compute_fraction_sum) {
    Real fractions = 0.0;
    if (value > denominator_tolerance) {
      for (std::size_t position = grid_offsets[grid_index];
           position < grid_offsets[grid_index + 1]; ++position) {
        const std::size_t incidence = grid_incidences[position];
        fractions += profiles[incidence_atom[incidence] * nshells +
                              incidence_shell[incidence]] /
                     value;
      }
    }
    fraction_sum[grid_index] = fractions;
  }
  if (value <= denominator_tolerance && rho[grid_index] != 0.0) {
    atomicAdd(uncovered_integral, rho[grid_index] * volume_element);
    atomicAdd(uncovered_points, 1ULL);
  }
}

__global__ void accumulate_shell_kernel(const std::size_t* shell_offsets,
                                        const std::size_t* shell_incidences,
                                        const std::size_t* incidence_grid,
                                        const Real* profiles,
                                        const Real* denominator,
                                        const Real* rho,
                                        std::size_t nshells,
                                        std::size_t shell_value_count,
                                        Real denominator_tolerance,
                                        Real* sum_density,
                                        Real* sum_weighted_density,
                                        Real* sum_weighted_points,
                                        unsigned long long* sum_points) {
  const std::size_t shell_value = blockIdx.x * blockDim.x + threadIdx.x;
  if (shell_value >= shell_value_count) return;
  Real density = 0.0;
  Real weighted_density = 0.0;
  Real weighted_points = 0.0;
  unsigned long long points = 0;
  for (std::size_t position = shell_offsets[shell_value];
       position < shell_offsets[shell_value + 1]; ++position) {
    const std::size_t incidence = shell_incidences[position];
    const Real denom = denominator[incidence_grid[incidence]];
    if (denom <= denominator_tolerance) continue;
    const Real fraction = profiles[shell_value] / denom;
    const Real local_density = fraction * rho[incidence_grid[incidence]];
    density += local_density;
    weighted_density += fraction * local_density;
    weighted_points += fraction;
    ++points;
  }
  sum_density[shell_value] = density;
  sum_weighted_density[shell_value] = weighted_density;
  sum_weighted_points[shell_value] = weighted_points;
  sum_points[shell_value] = points;
}

__global__ void population_kernel(const Real* sum_density,
                                  std::size_t nshells,
                                  std::size_t atom_count,
                                  Real volume_element,
                                  Real* populations) {
  const std::size_t atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) return;
  Real population = 0.0;
  for (std::size_t shell = 0; shell < nshells; ++shell) {
    population += sum_density[atom * nshells + shell];
  }
  populations[atom] = population * volume_element;
}

__global__ void build_vjp_grid_kernel(const std::size_t* grid_offsets,
                                      const std::size_t* grid_incidences,
                                      const std::size_t* incidence_atom,
                                      const std::size_t* incidence_shell,
                                      const Real* powered_profiles,
                                      const Real* upstream_populations,
                                      std::size_t nshells,
                                      std::size_t grid_size,
                                      Real denominator_tolerance,
                                      Real volume_element,
                                      Real* denominator,
                                      Real* upstream_fraction_sum,
                                      Real* density_gradient,
                                      unsigned long long* active_grid_points,
                                      unsigned long long* active_incidences) {
  const std::size_t grid_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (grid_index >= grid_size) return;
  Real value = 0.0;
  for (std::size_t position = grid_offsets[grid_index];
       position < grid_offsets[grid_index + 1]; ++position) {
    const std::size_t incidence = grid_incidences[position];
    value += powered_profiles[incidence_atom[incidence] * nshells +
                              incidence_shell[incidence]];
  }
  denominator[grid_index] = value;
  Real upstream_sum = 0.0;
  Real rho_gradient = 0.0;
  unsigned long long active = 0;
  if (value > denominator_tolerance) {
    for (std::size_t position = grid_offsets[grid_index];
         position < grid_offsets[grid_index + 1]; ++position) {
      const std::size_t incidence = grid_incidences[position];
      const std::size_t atom = incidence_atom[incidence];
      const Real fraction =
          powered_profiles[atom * nshells + incidence_shell[incidence]] / value;
      const Real upstream = upstream_populations[atom];
      upstream_sum += upstream * fraction;
      rho_gradient += upstream * fraction * volume_element;
      ++active;
    }
    atomicAdd(active_grid_points, 1ULL);
  }
  upstream_fraction_sum[grid_index] = upstream_sum;
  density_gradient[grid_index] = rho_gradient;
  atomicAdd(active_incidences, active);
}

__global__ void vjp_shell_kernel(const std::size_t* shell_offsets,
                                 const std::size_t* shell_incidences,
                                 const std::size_t* incidence_grid,
                                 const Real* original_profiles,
                                 const Real* denominator,
                                 const Real* rho,
                                 const Real* upstream_populations,
                                 const Real* upstream_fraction_sum,
                                 std::size_t nshells,
                                 std::size_t shell_value_count,
                                 Real localized_power,
                                 Real denominator_tolerance,
                                 Real volume_element,
                                 Real* profile_gradient) {
  const std::size_t shell_value = blockIdx.x * blockDim.x + threadIdx.x;
  if (shell_value >= shell_value_count) return;
  const std::size_t atom = shell_value / nshells;
  const Real original = original_profiles[shell_value];
  Real derivative = 0.0;
  if (localized_power == 1.0) {
    derivative = 1.0;
  } else if (original > 0.0) {
    derivative = localized_power * pow(original, localized_power - 1.0);
  }
  Real gradient = 0.0;
  for (std::size_t position = shell_offsets[shell_value];
       position < shell_offsets[shell_value + 1]; ++position) {
    const std::size_t incidence = shell_incidences[position];
    const std::size_t grid_index = incidence_grid[incidence];
    const Real denom = denominator[grid_index];
    if (denom <= denominator_tolerance) continue;
    const Real powered_gradient =
        rho[grid_index] * volume_element *
        (upstream_populations[atom] / denom -
         upstream_fraction_sum[grid_index] / denom);
    gradient += powered_gradient * derivative;
  }
  profile_gradient[shell_value] = gradient;
}

__global__ void vjp_atom_kernel(const std::size_t* atom_offsets,
                                const std::size_t* incidence_grid,
                                const std::size_t* incidence_shell,
                                const Real* original_profiles,
                                const Real* powered_profiles,
                                const Real* denominator,
                                const Real* rho,
                                const Real* upstream_populations,
                                const Real* upstream_fraction_sum,
                                std::size_t nshells,
                                std::size_t atom_count,
                                Real denominator_tolerance,
                                Real volume_element,
                                Real* populations,
                                Real* power_gradient_per_atom) {
  const std::size_t atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) return;
  Real population = 0.0;
  Real power_gradient = 0.0;
  for (std::size_t incidence = atom_offsets[atom];
       incidence < atom_offsets[atom + 1]; ++incidence) {
    const std::size_t grid_index = incidence_grid[incidence];
    const Real denom = denominator[grid_index];
    if (denom <= denominator_tolerance) continue;
    const std::size_t shell_value = atom * nshells + incidence_shell[incidence];
    const Real powered = powered_profiles[shell_value];
    const Real original = original_profiles[shell_value];
    population += rho[grid_index] * (powered / denom) * volume_element;
    const Real powered_gradient =
        rho[grid_index] * volume_element *
        (upstream_populations[atom] / denom -
         upstream_fraction_sum[grid_index] / denom);
    if (original > 0.0) {
      power_gradient += powered_gradient * powered * log(original);
    }
  }
  populations[atom] = population;
  power_gradient_per_atom[atom] = power_gradient;
}

__global__ void power_gradient_reduce_kernel(const Real* per_atom,
                                            std::size_t atom_count,
                                            Real* power_gradient) {
  if (threadIdx.x != 0) return;
  Real value = 0.0;
  for (std::size_t atom = 0; atom < atom_count; ++atom) value += per_atom[atom];
  power_gradient[0] = value;
}

}  // namespace

struct CudaPartitionWorkspace {
  CudaPartitionWorkspace(const System& system, const DensityGrid& grid,
                         const PartitionGeometry& geometry, std::size_t nshells)
      : system_size(system.size()),
        grid_size(grid.size()),
        nshells(nshells),
        volume_element(grid.volume_element),
        evaluated_images(geometry.evaluated_images),
        host_rho(grid.rho) {
    if (nshells == 0) throw Error("CUDA workspace requires radial shells");
    std::size_t incidence_count = 0;
    for (const auto& atom_incidences : geometry.incidences) {
      incidence_count += atom_incidences.size();
    }
    this->incidence_count = incidence_count;
    shell_value_count = system_size * nshells;
    integrated_electrons = 0.0;
    min_density = std::numeric_limits<Real>::infinity();
    for (Real value : host_rho) {
      integrated_electrons += value;
      min_density = std::min(min_density, value);
      if (value < 0.0) negative_integral += value * volume_element;
    }
    integrated_electrons *= volume_element;

    std::vector<std::size_t> incidence_atom;
    std::vector<std::size_t> incidence_grid;
    std::vector<std::size_t> incidence_shell;
    std::vector<std::size_t> atom_offsets(system_size + 1, 0);
    incidence_atom.reserve(incidence_count);
    incidence_grid.reserve(incidence_count);
    incidence_shell.reserve(incidence_count);
    for (std::size_t atom = 0; atom < geometry.incidences.size(); ++atom) {
      atom_offsets[atom + 1] = atom_offsets[atom] + geometry.incidences[atom].size();
      for (const auto& incidence : geometry.incidences[atom]) {
        if (incidence.grid_index >= grid.size() || incidence.shell >= nshells) {
          throw Error("CUDA workspace incidence index out of range");
        }
        incidence_atom.push_back(atom);
        incidence_grid.push_back(incidence.grid_index);
        incidence_shell.push_back(incidence.shell);
      }
    }

    std::vector<std::size_t> grid_offsets(grid_size + 1, 0);
    std::vector<std::size_t> shell_offsets(shell_value_count + 1, 0);
    for (std::size_t incidence = 0; incidence < incidence_count; ++incidence) {
      ++grid_offsets[incidence_grid[incidence] + 1];
      ++shell_offsets[incidence_atom[incidence] * nshells + incidence_shell[incidence] + 1];
    }
    for (std::size_t index = 0; index < grid_size; ++index) {
      grid_offsets[index + 1] += grid_offsets[index];
    }
    for (std::size_t index = 0; index < shell_value_count; ++index) {
      shell_offsets[index + 1] += shell_offsets[index];
    }
    std::vector<std::size_t> grid_cursor = grid_offsets;
    std::vector<std::size_t> shell_cursor = shell_offsets;
    std::vector<std::size_t> grid_incidences(incidence_count);
    std::vector<std::size_t> shell_incidences(incidence_count);
    for (std::size_t incidence = 0; incidence < incidence_count; ++incidence) {
      grid_incidences[grid_cursor[incidence_grid[incidence]]++] = incidence;
      shell_incidences[shell_cursor[incidence_atom[incidence] * nshells +
                                    incidence_shell[incidence]]++] = incidence;
    }

    d_rho = make_buffer<Real>(host_rho.size());
    d_original_profiles = make_buffer<Real>(system_size * nshells);
    d_profiles = make_buffer<Real>(system_size * nshells);
    d_upstream_populations = make_buffer<Real>(system_size);
    d_atom_offsets = make_buffer<std::size_t>(atom_offsets.size());
    d_incidence_atom = make_buffer<std::size_t>(incidence_count);
    d_incidence_grid = make_buffer<std::size_t>(incidence_count);
    d_incidence_shell = make_buffer<std::size_t>(incidence_count);
    d_grid_offsets = make_buffer<std::size_t>(grid_offsets.size());
    d_grid_incidences = make_buffer<std::size_t>(incidence_count);
    d_shell_offsets = make_buffer<std::size_t>(shell_offsets.size());
    d_shell_incidences = make_buffer<std::size_t>(incidence_count);
    d_denominator = make_buffer<Real>(grid_size);
    d_upstream_fraction_sum = make_buffer<Real>(grid_size);
    d_density_gradient = make_buffer<Real>(grid_size);
    d_profile_gradient = make_buffer<Real>(shell_value_count);
    d_power_gradient_per_atom = make_buffer<Real>(system_size);
    d_power_gradient = make_buffer<Real>(1);
    d_active_grid_points = make_buffer<unsigned long long>(1);
    d_active_incidences = make_buffer<unsigned long long>(1);
    d_fraction_sum = make_buffer<Real>(grid_size);
    d_sum_density = make_buffer<Real>(shell_value_count);
    d_sum_weighted_density = make_buffer<Real>(shell_value_count);
    d_sum_weighted_points = make_buffer<Real>(shell_value_count);
    d_sum_points = make_buffer<unsigned long long>(shell_value_count);
    d_populations = make_buffer<Real>(system_size);
    d_uncovered_integral = make_buffer<Real>(1);
    d_uncovered_points = make_buffer<unsigned long long>(1);

    check_cuda(cudaMemcpy(d_rho->data(), host_rho.data(),
                          host_rho.size() * sizeof(Real), cudaMemcpyHostToDevice),
               "cudaMemcpy rho");
    if (incidence_count > 0) {
      check_cuda(cudaMemcpy(d_incidence_atom->data(), incidence_atom.data(),
                            incidence_count * sizeof(std::size_t), cudaMemcpyHostToDevice),
                 "cudaMemcpy incidence atoms");
      check_cuda(cudaMemcpy(d_incidence_grid->data(), incidence_grid.data(),
                            incidence_count * sizeof(std::size_t), cudaMemcpyHostToDevice),
                 "cudaMemcpy incidence grid");
      check_cuda(cudaMemcpy(d_incidence_shell->data(), incidence_shell.data(),
                            incidence_count * sizeof(std::size_t), cudaMemcpyHostToDevice),
                 "cudaMemcpy incidence shells");
      check_cuda(cudaMemcpy(d_grid_incidences->data(), grid_incidences.data(),
                            incidence_count * sizeof(std::size_t), cudaMemcpyHostToDevice),
                 "cudaMemcpy grid incidences");
      check_cuda(cudaMemcpy(d_shell_incidences->data(), shell_incidences.data(),
                            incidence_count * sizeof(std::size_t), cudaMemcpyHostToDevice),
                 "cudaMemcpy shell incidences");
    }
    check_cuda(cudaMemcpy(d_grid_offsets->data(), grid_offsets.data(),
                          grid_offsets.size() * sizeof(std::size_t), cudaMemcpyHostToDevice),
               "cudaMemcpy grid offsets");
    check_cuda(cudaMemcpy(d_shell_offsets->data(), shell_offsets.data(),
                          shell_offsets.size() * sizeof(std::size_t), cudaMemcpyHostToDevice),
               "cudaMemcpy shell offsets");
    check_cuda(cudaMemcpy(d_atom_offsets->data(), atom_offsets.data(),
                          atom_offsets.size() * sizeof(std::size_t), cudaMemcpyHostToDevice),
               "cudaMemcpy atom offsets");
    for (cudaEvent_t& event : events) {
      check_cuda(cudaEventCreate(&event), "cudaEventCreate");
    }
  }

  ~CudaPartitionWorkspace() {
    for (cudaEvent_t event : events) cudaEventDestroy(event);
  }

  std::size_t system_size = 0;
  std::size_t grid_size = 0;
  std::size_t nshells = 0;
  std::size_t incidence_count = 0;
  std::size_t shell_value_count = 0;
  Real volume_element = 0.0;
  std::size_t evaluated_images = 0;
  Real integrated_electrons = 0.0;
  Real min_density = 0.0;
  Real negative_integral = 0.0;
  std::vector<Real> host_rho;
  std::unique_ptr<DeviceBuffer<Real>> d_rho;
  std::unique_ptr<DeviceBuffer<Real>> d_original_profiles;
  std::unique_ptr<DeviceBuffer<Real>> d_profiles;
  std::unique_ptr<DeviceBuffer<Real>> d_upstream_populations;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_atom_offsets;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_incidence_atom;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_incidence_grid;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_incidence_shell;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_grid_offsets;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_grid_incidences;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_shell_offsets;
  std::unique_ptr<DeviceBuffer<std::size_t>> d_shell_incidences;
  std::unique_ptr<DeviceBuffer<Real>> d_denominator;
  std::unique_ptr<DeviceBuffer<Real>> d_upstream_fraction_sum;
  std::unique_ptr<DeviceBuffer<Real>> d_density_gradient;
  std::unique_ptr<DeviceBuffer<Real>> d_profile_gradient;
  std::unique_ptr<DeviceBuffer<Real>> d_power_gradient_per_atom;
  std::unique_ptr<DeviceBuffer<Real>> d_power_gradient;
  std::unique_ptr<DeviceBuffer<unsigned long long>> d_active_grid_points;
  std::unique_ptr<DeviceBuffer<unsigned long long>> d_active_incidences;
  std::unique_ptr<DeviceBuffer<Real>> d_fraction_sum;
  std::unique_ptr<DeviceBuffer<Real>> d_sum_density;
  std::unique_ptr<DeviceBuffer<Real>> d_sum_weighted_density;
  std::unique_ptr<DeviceBuffer<Real>> d_sum_weighted_points;
  std::unique_ptr<DeviceBuffer<unsigned long long>> d_sum_points;
  std::unique_ptr<DeviceBuffer<Real>> d_populations;
  std::unique_ptr<DeviceBuffer<Real>> d_uncovered_integral;
  std::unique_ptr<DeviceBuffer<unsigned long long>> d_uncovered_points;
  cudaEvent_t events[8]{};
};

namespace {

ProfilePartitionResult partition_profiles_cuda_impl(
    const CudaPartitionWorkspace& workspace,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, bool compute_shells, bool full_diagnostics) {
  if (profiles.size() != workspace.system_size) {
    throw Error("CUDA workspace profile count mismatch");
  }
  for (const auto& profile : profiles) {
    if (profile.size() != workspace.nshells) {
      throw Error("CUDA workspace profile shell count mismatch");
    }
  }

  std::vector<std::vector<Real>> powered_profiles;
  const std::vector<std::vector<Real>>* active_profiles = &profiles;
  if (localized_power != 1.0) {
    powered_profiles = profiles;
    for (auto& profile : powered_profiles) {
      for (Real& value : profile) value = raised_weight(value, localized_power);
    }
    active_profiles = &powered_profiles;
  }
  std::vector<Real> flat_profiles(workspace.system_size * workspace.nshells);
  for (std::size_t atom = 0; atom < workspace.system_size; ++atom) {
    std::copy((*active_profiles)[atom].begin(), (*active_profiles)[atom].end(),
              flat_profiles.begin() + atom * workspace.nshells);
  }
  check_cuda(cudaMemcpy(workspace.d_profiles->data(), flat_profiles.data(),
                        flat_profiles.size() * sizeof(Real), cudaMemcpyHostToDevice),
             "cudaMemcpy profiles");
  check_cuda(cudaMemset(workspace.d_uncovered_integral->data(), 0, sizeof(Real)),
             "cudaMemset uncovered integral");
  check_cuda(cudaMemset(workspace.d_uncovered_points->data(), 0,
                        sizeof(unsigned long long)),
             "cudaMemset uncovered points");

  constexpr std::size_t threads = 256;
  const std::size_t grid_blocks = (workspace.grid_size + threads - 1) / threads;
  const std::size_t shell_blocks = (workspace.shell_value_count + threads - 1) / threads;
  check_cuda(cudaEventRecord(workspace.events[0]), "cudaEventRecord");
  build_denominator_kernel<<<static_cast<unsigned int>(grid_blocks),
                             static_cast<unsigned int>(threads)>>>(
      workspace.d_grid_offsets->data(), workspace.d_grid_incidences->data(),
      workspace.d_incidence_atom->data(), workspace.d_incidence_shell->data(),
      workspace.d_profiles->data(), workspace.nshells, workspace.grid_size,
      workspace.d_denominator->data(), workspace.d_rho->data(),
      denominator_tolerance, workspace.volume_element, workspace.d_fraction_sum->data(),
       workspace.d_uncovered_integral->data(), workspace.d_uncovered_points->data(),
       full_diagnostics);
  check_cuda(cudaGetLastError(), "build denominator launch");
  check_cuda(cudaEventRecord(workspace.events[1]), "cudaEventRecord");
  check_cuda(cudaEventRecord(workspace.events[2]), "cudaEventRecord");
  accumulate_shell_kernel<<<static_cast<unsigned int>(shell_blocks),
                            static_cast<unsigned int>(threads)>>>(
      workspace.d_shell_offsets->data(), workspace.d_shell_incidences->data(),
      workspace.d_incidence_grid->data(), workspace.d_profiles->data(),
      workspace.d_denominator->data(), workspace.d_rho->data(), workspace.nshells,
      workspace.shell_value_count, denominator_tolerance, workspace.d_sum_density->data(),
      workspace.d_sum_weighted_density->data(), workspace.d_sum_weighted_points->data(),
      workspace.d_sum_points->data());
  check_cuda(cudaGetLastError(), "accumulate launch");
  check_cuda(cudaEventRecord(workspace.events[3]), "cudaEventRecord");
  check_cuda(cudaEventRecord(workspace.events[6]), "cudaEventRecord");
  population_kernel<<<static_cast<unsigned int>((workspace.system_size + threads - 1) / threads),
                      static_cast<unsigned int>(threads)>>>(
      workspace.d_sum_density->data(), workspace.nshells, workspace.system_size,
      workspace.volume_element, workspace.d_populations->data());
  check_cuda(cudaGetLastError(), "population launch");
  check_cuda(cudaDeviceSynchronize(), "partition kernels");
  check_cuda(cudaEventRecord(workspace.events[7]), "cudaEventRecord");
  check_cuda(cudaEventSynchronize(workspace.events[7]), "cudaEventSynchronize");

  auto elapsed_ms = [&](int begin, int end) {
    float milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&milliseconds, workspace.events[begin],
                                    workspace.events[end]),
               "cudaEventElapsedTime");
    return static_cast<Real>(milliseconds) / 1000.0;
  };

  std::vector<Real> denominator;
  std::vector<Real> fraction_sum;
  if (full_diagnostics) {
    denominator.resize(workspace.grid_size);
    fraction_sum.resize(workspace.grid_size);
  }
  std::vector<Real> populations(workspace.system_size);
  std::vector<Real> sum_density(workspace.shell_value_count);
  std::vector<Real> sum_weighted_density(workspace.shell_value_count);
  std::vector<Real> sum_weighted_points(workspace.shell_value_count);
  std::vector<unsigned long long> sum_points(workspace.shell_value_count);
  if (full_diagnostics) {
    check_cuda(cudaMemcpy(denominator.data(), workspace.d_denominator->data(),
                          denominator.size() * sizeof(Real), cudaMemcpyDeviceToHost),
               "cudaMemcpy denominator");
    check_cuda(cudaMemcpy(fraction_sum.data(), workspace.d_fraction_sum->data(),
                          fraction_sum.size() * sizeof(Real), cudaMemcpyDeviceToHost),
               "cudaMemcpy fraction sum");
  }
  check_cuda(cudaMemcpy(populations.data(), workspace.d_populations->data(),
                        populations.size() * sizeof(Real), cudaMemcpyDeviceToHost),
             "cudaMemcpy populations");
  check_cuda(cudaMemcpy(sum_density.data(), workspace.d_sum_density->data(),
                        sum_density.size() * sizeof(Real), cudaMemcpyDeviceToHost),
             "cudaMemcpy sum density");
  check_cuda(cudaMemcpy(sum_weighted_density.data(), workspace.d_sum_weighted_density->data(),
                        sum_weighted_density.size() * sizeof(Real), cudaMemcpyDeviceToHost),
             "cudaMemcpy weighted density");
  check_cuda(cudaMemcpy(sum_weighted_points.data(), workspace.d_sum_weighted_points->data(),
                        sum_weighted_points.size() * sizeof(Real), cudaMemcpyDeviceToHost),
             "cudaMemcpy weighted points");
  check_cuda(cudaMemcpy(sum_points.data(), workspace.d_sum_points->data(),
                        sum_points.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost),
             "cudaMemcpy points");

  ProfilePartitionResult result;
  result.populations = std::move(populations);
  if (compute_shells) {
    result.shells.resize(workspace.system_size);
    for (std::size_t atom = 0; atom < workspace.system_size; ++atom) {
      auto& shells = result.shells[atom];
      shells.sum_density.resize(workspace.nshells);
      shells.sum_weighted_density.resize(workspace.nshells);
      shells.sum_weighted_points.resize(workspace.nshells);
      shells.sum_points.resize(workspace.nshells);
      for (std::size_t shell = 0; shell < workspace.nshells; ++shell) {
        const std::size_t offset = atom * workspace.nshells + shell;
        shells.sum_density[shell] = sum_density[offset];
        shells.sum_weighted_density[shell] = sum_weighted_density[offset];
        shells.sum_weighted_points[shell] = sum_weighted_points[offset];
        shells.sum_points[shell] = static_cast<std::size_t>(sum_points[offset]);
      }
    }
  }

  Real uncovered_integral = 0.0;
  Real max_fraction_error = 0.0;
  std::size_t uncovered_points = 0;
  if (full_diagnostics) {
    for (std::size_t index = 0; index < workspace.grid_size; ++index) {
      const Real rho = workspace.host_rho[index];
      if (denominator[index] <= denominator_tolerance) {
        if (rho != 0.0) {
          ++uncovered_points;
          uncovered_integral += rho * workspace.volume_element;
        }
      } else {
        max_fraction_error =
            std::max(max_fraction_error, std::abs(fraction_sum[index] - 1.0));
      }
    }
  } else {
    check_cuda(cudaMemcpy(&uncovered_integral, workspace.d_uncovered_integral->data(),
                          sizeof(Real), cudaMemcpyDeviceToHost),
               "cudaMemcpy uncovered integral");
    unsigned long long uncovered_points_device = 0;
    check_cuda(cudaMemcpy(&uncovered_points_device, workspace.d_uncovered_points->data(),
                          sizeof(unsigned long long), cudaMemcpyDeviceToHost),
               "cudaMemcpy uncovered points");
    uncovered_points = static_cast<std::size_t>(uncovered_points_device);
  }
  result.diagnostics["integrated_electrons"] = workspace.integrated_electrons;
  result.diagnostics["min_density"] = workspace.min_density;
  result.diagnostics["negative_density_integral"] = workspace.negative_integral;
  result.diagnostics["uncovered_density_integral"] = uncovered_integral;
  result.diagnostics["uncovered_density_points"] = static_cast<Real>(uncovered_points);
  result.diagnostics["max_fraction_sum_error"] = max_fraction_error;
  result.diagnostics["evaluated_atom_images"] =
      static_cast<Real>(workspace.evaluated_images);
  result.diagnostics["cuda_denominator_seconds"] = elapsed_ms(0, 1);
  result.diagnostics["cuda_accumulate_seconds"] = elapsed_ms(2, 3);
  result.diagnostics["cuda_fraction_sum_seconds"] = 0.0;
  result.diagnostics["cuda_population_seconds"] = elapsed_ms(6, 7);
  return result;
}

ProfilePartitionVjpResult partition_profiles_vjp_cuda_impl(
    const CudaPartitionWorkspace& workspace,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance,
    const std::vector<Real>& upstream_populations) {
  if (profiles.size() != workspace.system_size ||
      upstream_populations.size() != workspace.system_size) {
    throw Error("CUDA VJP profile/upstream size mismatch");
  }
  if (!(localized_power > 0.0) || !std::isfinite(localized_power) ||
      !(denominator_tolerance >= 0.0) ||
      !std::isfinite(denominator_tolerance)) {
    throw Error("CUDA VJP requires positive finite power and nonnegative tolerance");
  }
  const std::size_t profile_value_count =
      workspace.system_size * workspace.nshells;
  std::vector<Real> flat_original(profile_value_count);
  std::vector<Real> flat_powered(profile_value_count);
  for (std::size_t atom = 0; atom < workspace.system_size; ++atom) {
    if (profiles[atom].size() != workspace.nshells) {
      throw Error("CUDA VJP profile shell count mismatch");
    }
    for (std::size_t shell = 0; shell < workspace.nshells; ++shell) {
      const Real value = profiles[atom][shell];
      if (!std::isfinite(value) || value < 0.0) {
        throw Error("CUDA VJP requires nonnegative finite profiles");
      }
      if (value == 0.0 && localized_power < 1.0) {
        throw Error("zero profile has a singular power derivative");
      }
      const std::size_t index = atom * workspace.nshells + shell;
      flat_original[index] = value;
      flat_powered[index] = raised_weight(value, localized_power);
    }
  }
  for (Real upstream : upstream_populations) {
    if (!std::isfinite(upstream)) {
      throw Error("non-finite CUDA VJP upstream population");
    }
  }

  check_cuda(cudaMemcpy(workspace.d_original_profiles->data(),
                        flat_original.data(),
                        flat_original.size() * sizeof(Real),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy original profiles");
  check_cuda(cudaMemcpy(workspace.d_profiles->data(), flat_powered.data(),
                        flat_powered.size() * sizeof(Real),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy powered profiles");
  check_cuda(cudaMemcpy(workspace.d_upstream_populations->data(),
                        upstream_populations.data(),
                        upstream_populations.size() * sizeof(Real),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy upstream populations");
  check_cuda(cudaMemset(workspace.d_active_grid_points->data(), 0,
                        sizeof(unsigned long long)),
             "cudaMemset active grid points");
  check_cuda(cudaMemset(workspace.d_active_incidences->data(), 0,
                        sizeof(unsigned long long)),
             "cudaMemset active incidences");

  constexpr std::size_t threads = 256;
  const std::size_t grid_blocks =
      (workspace.grid_size + threads - 1) / threads;
  const std::size_t shell_blocks =
      (workspace.shell_value_count + threads - 1) / threads;
  const std::size_t atom_blocks =
      (workspace.system_size + threads - 1) / threads;
  build_vjp_grid_kernel<<<static_cast<unsigned int>(grid_blocks),
                          static_cast<unsigned int>(threads)>>>(
      workspace.d_grid_offsets->data(), workspace.d_grid_incidences->data(),
      workspace.d_incidence_atom->data(), workspace.d_incidence_shell->data(),
      workspace.d_profiles->data(), workspace.d_upstream_populations->data(),
      workspace.nshells, workspace.grid_size, denominator_tolerance,
      workspace.volume_element, workspace.d_denominator->data(),
      workspace.d_upstream_fraction_sum->data(),
      workspace.d_density_gradient->data(),
      workspace.d_active_grid_points->data(),
      workspace.d_active_incidences->data());
  check_cuda(cudaGetLastError(), "CUDA VJP grid launch");

  vjp_shell_kernel<<<static_cast<unsigned int>(shell_blocks),
                     static_cast<unsigned int>(threads)>>>(
      workspace.d_shell_offsets->data(), workspace.d_shell_incidences->data(),
      workspace.d_incidence_grid->data(), workspace.d_original_profiles->data(),
      workspace.d_denominator->data(), workspace.d_rho->data(),
      workspace.d_upstream_populations->data(),
      workspace.d_upstream_fraction_sum->data(), workspace.nshells,
      workspace.shell_value_count, localized_power, denominator_tolerance,
      workspace.volume_element, workspace.d_profile_gradient->data());
  check_cuda(cudaGetLastError(), "CUDA VJP shell launch");

  vjp_atom_kernel<<<static_cast<unsigned int>(atom_blocks),
                    static_cast<unsigned int>(threads)>>>(
      workspace.d_atom_offsets->data(), workspace.d_incidence_grid->data(),
      workspace.d_incidence_shell->data(),
      workspace.d_original_profiles->data(), workspace.d_profiles->data(),
      workspace.d_denominator->data(), workspace.d_rho->data(),
      workspace.d_upstream_populations->data(),
      workspace.d_upstream_fraction_sum->data(), workspace.nshells,
      workspace.system_size, denominator_tolerance, workspace.volume_element,
      workspace.d_populations->data(),
      workspace.d_power_gradient_per_atom->data());
  check_cuda(cudaGetLastError(), "CUDA VJP atom launch");

  power_gradient_reduce_kernel<<<1, 1>>>(
      workspace.d_power_gradient_per_atom->data(), workspace.system_size,
      workspace.d_power_gradient->data());
  check_cuda(cudaGetLastError(), "CUDA VJP power reduce launch");
  check_cuda(cudaDeviceSynchronize(), "CUDA VJP kernels");

  ProfilePartitionVjpResult result;
  result.populations.resize(workspace.system_size);
  result.density_gradient.resize(workspace.grid_size);
  result.profile_gradient.assign(
      workspace.system_size, std::vector<Real>(workspace.nshells, 0.0));
  check_cuda(cudaMemcpy(result.populations.data(), workspace.d_populations->data(),
                        result.populations.size() * sizeof(Real),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy VJP populations");
  check_cuda(cudaMemcpy(result.density_gradient.data(),
                        workspace.d_density_gradient->data(),
                        result.density_gradient.size() * sizeof(Real),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy VJP density gradient");
  std::vector<Real> flat_profile_gradient(profile_value_count);
  check_cuda(cudaMemcpy(flat_profile_gradient.data(),
                        workspace.d_profile_gradient->data(),
                        flat_profile_gradient.size() * sizeof(Real),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy VJP profile gradient");
  for (std::size_t atom = 0; atom < workspace.system_size; ++atom) {
    std::copy(flat_profile_gradient.begin() + atom * workspace.nshells,
              flat_profile_gradient.begin() + (atom + 1) * workspace.nshells,
              result.profile_gradient[atom].begin());
  }
  check_cuda(cudaMemcpy(&result.localized_power_gradient,
                        workspace.d_power_gradient->data(), sizeof(Real),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy VJP power gradient");
  unsigned long long active_grid_points = 0;
  unsigned long long active_incidences = 0;
  check_cuda(cudaMemcpy(&active_grid_points,
                        workspace.d_active_grid_points->data(),
                        sizeof(unsigned long long), cudaMemcpyDeviceToHost),
             "cudaMemcpy VJP active grid points");
  check_cuda(cudaMemcpy(&active_incidences,
                        workspace.d_active_incidences->data(),
                        sizeof(unsigned long long), cudaMemcpyDeviceToHost),
             "cudaMemcpy VJP active incidences");
  result.active_grid_points = static_cast<std::size_t>(active_grid_points);
  result.active_incidences = static_cast<std::size_t>(active_incidences);
  result.derivative_mode = "fixed_geometry_stockholder_vjp_cuda";
  return result;
}

}  // namespace

CudaPartitionWorkspacePtr create_cuda_partition_workspace(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    std::size_t nshells) {
  system.validate();
  grid.validate();
  if (geometry.incidences.size() != system.size()) {
    throw Error("CUDA workspace geometry size mismatch");
  }
  return std::make_shared<CudaPartitionWorkspace>(system, grid, geometry, nshells);
}

ProfilePartitionResult partition_profiles_cuda(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, bool compute_shells, bool full_diagnostics,
    CudaPartitionWorkspacePtr workspace) {
  if (!workspace) throw Error("CUDA partition workspace is null");
  if (workspace->system_size != system.size() || workspace->grid_size != grid.size()) {
    throw Error("CUDA workspace does not match system/grid");
  }
  return partition_profiles_cuda_impl(*workspace, profiles, localized_power,
                                      denominator_tolerance, compute_shells,
                                      full_diagnostics);
}

ProfilePartitionResult partition_profiles_cuda(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, bool compute_shells) {
  if (profiles.empty()) throw Error("empty CUDA profile list");
  auto workspace = create_cuda_partition_workspace(system, grid, geometry,
                                                   profiles.front().size());
  return partition_profiles_cuda(system, grid, geometry, profiles, localized_power,
                                 denominator_tolerance, compute_shells,
                                 true, std::move(workspace));
}

ProfilePartitionVjpResult partition_profiles_vjp_cuda(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, const std::vector<Real>& upstream_populations,
    CudaPartitionWorkspacePtr workspace) {
  system.validate();
  grid.validate();
  if (!workspace) throw Error("CUDA VJP workspace is null");
  if (workspace->system_size != system.size() ||
      workspace->grid_size != grid.size() ||
      geometry.incidences.size() != system.size() ||
      geometry.evaluated_images != workspace->evaluated_images) {
    throw Error("CUDA VJP workspace does not match system/grid/geometry");
  }
  std::size_t incidence_count = 0;
  for (const auto& incidences : geometry.incidences) {
    incidence_count += incidences.size();
  }
  if (incidence_count != workspace->incidence_count) {
    throw Error("CUDA VJP workspace incidence count mismatch");
  }
  return partition_profiles_vjp_cuda_impl(
      *workspace, profiles, localized_power, denominator_tolerance,
      upstream_populations);
}

ProfilePartitionVjpResult partition_profiles_vjp_cuda(
    const System& system, const DensityGrid& grid, const PartitionGeometry& geometry,
    const std::vector<std::vector<Real>>& profiles, Real localized_power,
    Real denominator_tolerance, const std::vector<Real>& upstream_populations) {
  if (profiles.empty()) throw Error("empty CUDA VJP profile list");
  auto workspace = create_cuda_partition_workspace(
      system, grid, geometry, profiles.front().size());
  return partition_profiles_vjp_cuda(
      system, grid, geometry, profiles, localized_power, denominator_tolerance,
      upstream_populations, std::move(workspace));
}

}  // namespace densityforge
