#include "densityforge/wfx.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace densityforge {
namespace {

constexpr Real kPi = 3.141592653589793238462643383279502884;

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

std::vector<Real> parse_numbers(const std::string& text) {
  std::istringstream input(text);
  std::vector<Real> values;
  Real value = 0.0;
  while (input >> value) values.push_back(value);
  return values;
}

std::vector<std::string> parse_lines(const std::vector<std::string>& lines) {
  std::vector<std::string> values;
  for (const auto& line : lines) {
    const std::string value = trim(line);
    if (!value.empty()) values.push_back(value);
  }
  return values;
}

std::array<int, 3> primitive_powers(int type) {
  switch (type) {
    case 1: return {0, 0, 0};
    case 2: return {1, 0, 0};
    case 3: return {0, 1, 0};
    case 4: return {0, 0, 1};
    case 5: return {2, 0, 0};
    case 6: return {0, 2, 0};
    case 7: return {0, 0, 2};
    case 8: return {1, 1, 0};
    case 9: return {1, 0, 1};
    case 10: return {0, 1, 1};
    case 11: return {3, 0, 0};
    case 12: return {0, 3, 0};
    case 13: return {0, 0, 3};
    case 14: return {2, 1, 0};
    case 15: return {2, 0, 1};
    case 16: return {0, 2, 1};
    case 17: return {1, 2, 0};
    case 18: return {1, 0, 2};
    case 19: return {0, 1, 2};
    case 20: return {1, 1, 1};
    case 21: return {4, 0, 0};
    case 22: return {0, 4, 0};
    case 23: return {0, 0, 4};
    case 24: return {3, 1, 0};
    case 25: return {3, 0, 1};
    case 26: return {1, 3, 0};
    case 27: return {0, 3, 1};
    case 28: return {1, 0, 3};
    case 29: return {0, 1, 3};
    case 30: return {2, 2, 0};
    case 31: return {2, 0, 2};
    case 32: return {0, 2, 2};
    case 33: return {2, 1, 1};
    case 34: return {1, 2, 1};
    case 35: return {1, 1, 2};
    default: throw Error("unsupported WFX primitive type");
  }
}

Real integer_power(Real value, int exponent) {
  Real result = 1.0;
  for (int i = 0; i < exponent; ++i) result *= value;
  return result;
}

Real binomial(int n, int k) {
  if (k < 0 || k > n) return 0.0;
  Real result = 1.0;
  for (int i = 1; i <= k; ++i) {
    result *= static_cast<Real>(n - k + i) / static_cast<Real>(i);
  }
  return result;
}

std::vector<Real> finite_gaussian_moments(Real alpha, Real lower, Real upper,
                                           int max_power) {
  std::vector<Real> moments(static_cast<std::size_t>(max_power + 1), 0.0);
  const Real root = std::sqrt(alpha);
  moments[0] = std::sqrt(kPi) / (2.0 * root) *
               (std::erf(root * upper) - std::erf(root * lower));
  for (int power = 1; power <= max_power; ++power) {
    moments[power] =
        (integer_power(lower, power - 1) * std::exp(-alpha * lower * lower) -
         integer_power(upper, power - 1) * std::exp(-alpha * upper * upper)) /
            (2.0 * alpha) +
        (power >= 2 ? (power - 1) * moments[power - 2] / (2.0 * alpha) : 0.0);
  }
  return moments;
}

Real infinite_gaussian_moment(int power, Real alpha) {
  if (power % 2 == 1) return 0.0;
  Real double_factorial = 1.0;
  for (int i = 1; i < power; i += 2) double_factorial *= i;
  return std::sqrt(kPi / alpha) * double_factorial /
         std::pow(2.0 * alpha, power / 2);
}

Real gaussian_product_overlap(const WfxPrimitive& first,
                              const WfxPrimitive& second,
                              const Vec3& first_center,
                              const Vec3& second_center) {
  const Real alpha = first.exponent + second.exponent;
  Real overlap = 1.0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const Real a = first_center[axis];
    const Real b = second_center[axis];
    const Real product_center =
        (first.exponent * a + second.exponent * b) / alpha;
    const Real common = std::exp(-first.exponent * second.exponent *
                                 (a - b) * (a - b) / alpha);
    Real axis_overlap = 0.0;
    for (int i = 0; i <= first.powers[axis]; ++i) {
      for (int j = 0; j <= second.powers[axis]; ++j) {
        axis_overlap +=
            binomial(first.powers[axis], i) * binomial(second.powers[axis], j) *
            integer_power(product_center - a, first.powers[axis] - i) *
            integer_power(product_center - b, second.powers[axis] - j) *
            infinite_gaussian_moment(i + j, alpha);
      }
    }
    overlap *= common * axis_overlap;
  }
  return overlap;
}

Real gaussian_product_voxel_integral(const WfxPrimitive& first,
                                     const WfxPrimitive& second,
                                     const Vec3& first_center,
                                     const Vec3& second_center,
                                     const Vec3& lower, const Vec3& upper) {
  const Real alpha = first.exponent + second.exponent;
  Real integral = 1.0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const Real a = first_center[axis];
    const Real b = second_center[axis];
    const Real product_center =
        (first.exponent * a + second.exponent * b) / alpha;
    const Real common = std::exp(-first.exponent * second.exponent *
                                 (a - b) * (a - b) / alpha);
    const int max_power = first.powers[axis] + second.powers[axis];
    const auto moments = finite_gaussian_moments(
        alpha, lower[axis] - product_center, upper[axis] - product_center,
        max_power);
    std::vector<Real> polynomial(static_cast<std::size_t>(max_power + 1), 0.0);
    for (int i = 0; i <= first.powers[axis]; ++i) {
      for (int j = 0; j <= second.powers[axis]; ++j) {
        polynomial[i + j] +=
            binomial(first.powers[axis], i) * binomial(second.powers[axis], j) *
            integer_power(product_center - a, first.powers[axis] - i) *
            integer_power(product_center - b, second.powers[axis] - j);
      }
    }
    Real axis_integral = 0.0;
    for (int power = 0; power <= max_power; ++power) {
      axis_integral += polynomial[power] * moments[power];
    }
    integral *= common * axis_integral;
  }
  return integral;
}

}  // namespace

WfxData read_wfx(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw Error("cannot open WFX file: " + path.string());
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(input, line)) lines.push_back(line);

  auto find_open = [&](const std::string& name) -> std::size_t {
    const std::string tag = "<" + lowercase(name) + ">";
    for (std::size_t i = 0; i < lines.size(); ++i) {
      if (lowercase(trim(lines[i])) == tag) return i;
    }
    throw Error("WFX missing tag <" + name + ">");
  };
  auto collect_body = [&](const std::string& name) -> std::vector<std::string> {
    const std::size_t open = find_open(name);
    const std::string close = "</" + lowercase(name) + ">";
    std::vector<std::string> body;
    for (std::size_t i = open + 1; i < lines.size(); ++i) {
      if (lowercase(trim(lines[i])) == close) return body;
      body.push_back(lines[i]);
    }
    throw Error("WFX missing closing tag </" + name + ">");
  };
  auto scalar = [&](const std::string& name) -> Real {
    const auto body = collect_body(name);
    const auto values = parse_numbers(body.front());
    if (values.size() != 1) throw Error("WFX scalar <" + name + "> is invalid");
    return values[0];
  };
  auto has_tag = [&](const std::string& name) {
    const std::string tag = "<" + lowercase(name) + ">";
    for (const auto& line : lines) {
      if (lowercase(trim(line)) == tag) return true;
    }
    return false;
  };
  auto optional_scalar = [&](const std::string& name, Real fallback) {
    return has_tag(name) ? scalar(name) : fallback;
  };
  auto numeric_array = [&](const std::string& name) -> std::vector<Real> {
    std::vector<Real> values;
    for (const auto& body_line : collect_body(name)) {
      auto line_values = parse_numbers(body_line);
      values.insert(values.end(), line_values.begin(), line_values.end());
    }
    return values;
  };

  const auto keywords = lowercase(collect_body("Keywords").front());
  if (keywords.find("gto") == std::string::npos) {
    throw Error("WFX first version supports only GTO basis sets");
  }
  const Real translation_vectors = optional_scalar("Number of Translation Vectors", 0.0);
  if (translation_vectors != 0.0) {
    throw Error("WFX first version supports only nonperiodic systems");
  }
  if (scalar("Number of Core Electrons") != 0.0) {
    throw Error("WFX first version supports only all-electron systems");
  }

  WfxData wfx;
  const std::size_t natoms = static_cast<std::size_t>(scalar("Number of Nuclei"));
  const std::size_t nprimitives = static_cast<std::size_t>(scalar("Number of Primitives"));
  const std::size_t norbitals = static_cast<std::size_t>(scalar("Number of Occupied Molecular Orbitals"));
  if (natoms == 0 || nprimitives == 0 || norbitals == 0) {
    throw Error("WFX contains no atoms, primitives, or occupied orbitals");
  }

  const auto atomic_numbers = numeric_array("Atomic Numbers");
  const auto nuclear_charges = numeric_array("Nuclear Charges");
  const auto coordinates = numeric_array("Nuclear Cartesian Coordinates");
  if (atomic_numbers.size() != natoms || nuclear_charges.size() != natoms ||
      coordinates.size() != 3 * natoms) {
    throw Error("WFX nuclear array size mismatch");
  }

  wfx.system.Z.reserve(natoms);
  wfx.system.R.reserve(natoms);
  for (std::size_t atom = 0; atom < natoms; ++atom) {
    const int atomic_number = static_cast<int>(std::lround(atomic_numbers[atom]));
    if (std::abs(nuclear_charges[atom] - atomic_numbers[atom]) > 1e-6) {
      throw Error("WFX nuclear charge differs from atomic number");
    }
    wfx.system.Z.push_back(atomic_number);
    wfx.system.R.push_back({coordinates[3 * atom], coordinates[3 * atom + 1],
                            coordinates[3 * atom + 2]});
  }
  wfx.system.total_charge = scalar("Net Charge");
  wfx.system.density_kind = DensityKind::AllElectron;
  wfx.declared_electrons = scalar("Number of Electrons");

  const auto centers = numeric_array("Primitive Centers");
  const auto types = numeric_array("Primitive Types");
  const auto exponents = numeric_array("Primitive Exponents");
  if (centers.size() != nprimitives || types.size() != nprimitives ||
      exponents.size() != nprimitives) {
    throw Error("WFX primitive array size mismatch");
  }
  wfx.primitives.reserve(nprimitives);
  for (std::size_t primitive = 0; primitive < nprimitives; ++primitive) {
    const int center = static_cast<int>(std::lround(centers[primitive])) - 1;
    const int type = static_cast<int>(std::lround(types[primitive]));
    if (center < 0 || static_cast<std::size_t>(center) >= natoms) {
      throw Error("WFX primitive center out of range");
    }
    if (!(exponents[primitive] > 0.0) || !std::isfinite(exponents[primitive])) {
      throw Error("WFX primitive exponent must be positive and finite");
    }
    wfx.primitives.push_back({static_cast<std::size_t>(center), primitive_powers(type),
                              exponents[primitive]});
  }

  const auto occupations = numeric_array("Molecular Orbital Occupation Numbers");
  const auto spin_lines = parse_lines(collect_body("Molecular Orbital Spin Types"));
  if (occupations.size() != norbitals || spin_lines.size() != norbitals) {
    throw Error("WFX orbital metadata size mismatch");
  }

  const std::size_t mo_open = find_open("Molecular Orbital Primitive Coefficients");
  const std::string mo_close = "</molecular orbital primitive coefficients>";
  std::size_t cursor = mo_open + 1;
  wfx.orbitals.reserve(norbitals);
  for (std::size_t orbital = 0; orbital < norbitals; ++orbital) {
    while (cursor < lines.size() &&
           lowercase(trim(lines[cursor])) != "<mo number>") {
      if (lowercase(trim(lines[cursor])) == mo_close) {
        throw Error("WFX ended before all MO coefficient blocks");
      }
      ++cursor;
    }
    if (cursor >= lines.size()) throw Error("WFX missing <MO Number>");
    const auto number_values = parse_numbers(lines[cursor + 1]);
    if (number_values.size() != 1 ||
        static_cast<std::size_t>(std::lround(number_values[0])) != orbital + 1) {
      throw Error("WFX MO numbering is not contiguous");
    }
    cursor += 2;
    std::vector<Real> coefficients;
    while (cursor < lines.size()) {
      const std::string lowered = lowercase(trim(lines[cursor]));
      if (lowered == mo_close || lowered == "<mo number>") break;
      if (lowered.rfind("<", 0) == 0) {
        ++cursor;
        continue;
      }
      auto values = parse_numbers(lines[cursor]);
      coefficients.insert(coefficients.end(), values.begin(), values.end());
      ++cursor;
    }
    if (coefficients.size() != nprimitives) {
      throw Error("WFX MO coefficient count mismatch");
    }
    WfxOrbital data;
    data.occupation = occupations[orbital];
    const std::string spin = lowercase(spin_lines[orbital]);
    if (spin == "alpha") {
      data.spin = WfxSpinType::Alpha;
    } else if (spin == "beta") {
      data.spin = WfxSpinType::Beta;
    } else if (spin == "alpha and beta") {
      data.spin = WfxSpinType::ClosedShell;
    } else {
      throw Error("unsupported WFX spin type: " + spin_lines[orbital]);
    }
    data.coefficients = std::move(coefficients);
    for (std::size_t primitive = 0; primitive < nprimitives; ++primitive) {
      if (data.coefficients[primitive] != 0.0) {
        data.nonzero_primitives.push_back(primitive);
      }
    }
    wfx.orbitals.push_back(std::move(data));
  }

  Real occupation_sum = 0.0;
  for (const auto& orbital : wfx.orbitals) occupation_sum += orbital.occupation;
  Real nuclear_sum = 0.0;
  for (int atomic_number : wfx.system.Z) nuclear_sum += atomic_number;
  if (std::abs(occupation_sum - wfx.declared_electrons) > 1e-3 ||
      std::abs(nuclear_sum - wfx.system.total_charge - wfx.declared_electrons) > 1e-3) {
    throw Error("WFX electron count is inconsistent with occupations or nuclear charges");
  }

  wfx.system.provenance["source_format"] = "gaussian_wfx";
  wfx.system.provenance["source_path"] = path.string();
  wfx.provenance["source_format"] = "gaussian_wfx";
  wfx.provenance["basis_set_type"] = "GTO";
  wfx.provenance["primitive_count"] = std::to_string(nprimitives);
  wfx.provenance["orbital_count"] = std::to_string(norbitals);
  wfx.system.validate();
  return wfx;
}

DensityGrid wfx_density_grid(WfxData& wfx, const WfxGridOptions& options) {
  if (!(options.spacing > 0.0) || !(options.padding >= 0.0) ||
      !std::isfinite(options.spacing) || !std::isfinite(options.padding) ||
      options.threads <= 0) {
    throw Error("invalid WFX grid options");
  }
  Vec3 minimum = wfx.system.R.front();
  Vec3 maximum = wfx.system.R.front();
  for (const Vec3& position : wfx.system.R) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      minimum[axis] = std::min(minimum[axis], position[axis]);
      maximum[axis] = std::max(maximum[axis], position[axis]);
    }
  }

  DensityGrid grid;
  grid.grid_vectors = {{{options.spacing, 0.0, 0.0},
                        {0.0, options.spacing, 0.0},
                        {0.0, 0.0, options.spacing}}};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const Real length = maximum[axis] - minimum[axis] + 2.0 * options.padding;
    grid.shape[axis] = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(length / options.spacing)));
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const Real center = 0.5 * (minimum[axis] + maximum[axis]);
    grid.origin[axis] =
        center - 0.5 * static_cast<Real>(grid.shape[axis] - 1) * options.spacing;
  }
  const std::uint64_t point_count = static_cast<std::uint64_t>(grid.shape[0]) *
                                    static_cast<std::uint64_t>(grid.shape[1]) *
                                    static_cast<std::uint64_t>(grid.shape[2]);
  if (point_count > 50000000ULL) throw Error("WFX density grid is too large");
  grid.rho.resize(static_cast<std::size_t>(point_count));
  grid.volume_element = options.spacing * options.spacing * options.spacing;
  grid.representation = "all-electron";
  grid.expected_electrons = wfx.declared_electrons;
  grid.has_expected_electrons = true;
  grid.metadata["source_format"] = "gaussian_wfx";
  grid.metadata["grid_spacing_bohr"] = std::to_string(options.spacing);
  grid.metadata["grid_padding_bohr"] = std::to_string(options.padding);

  auto evaluate_range = [&](std::size_t begin, std::size_t end) {
    std::vector<Real> primitive_values(wfx.primitives.size());
    for (std::size_t index = begin; index < end; ++index) {
      const std::size_t i = index / (grid.shape[1] * grid.shape[2]);
      const std::size_t remainder = index % (grid.shape[1] * grid.shape[2]);
      const std::size_t j = remainder / grid.shape[2];
      const std::size_t k = remainder % grid.shape[2];
      const Vec3 point = grid.point(i, j, k);
      for (std::size_t primitive = 0; primitive < wfx.primitives.size(); ++primitive) {
        const auto& data = wfx.primitives[primitive];
        const Vec3& center = wfx.system.R[data.center];
        const Real dx = point[0] - center[0];
        const Real dy = point[1] - center[1];
        const Real dz = point[2] - center[2];
        primitive_values[primitive] =
            integer_power(dx, data.powers[0]) * integer_power(dy, data.powers[1]) *
            integer_power(dz, data.powers[2]) *
            std::exp(-data.exponent * (dx * dx + dy * dy + dz * dz));
      }
      Real density = 0.0;
      for (const auto& orbital : wfx.orbitals) {
        Real value = 0.0;
        for (std::size_t primitive : orbital.nonzero_primitives) {
          value += orbital.coefficients[primitive] * primitive_values[primitive];
        }
        density += orbital.occupation * value * value;
      }
      grid.rho[index] = density;
    }
  };
  const std::size_t thread_count = std::min<std::size_t>(
      static_cast<std::size_t>(options.threads), grid.rho.size());
  std::vector<std::thread> workers;
  workers.reserve(thread_count - 1);
  for (std::size_t thread = 1; thread < thread_count; ++thread) {
    const std::size_t begin = grid.rho.size() * thread / thread_count;
    const std::size_t end = grid.rho.size() * (thread + 1) / thread_count;
    workers.emplace_back(evaluate_range, begin, end);
  }
  evaluate_range(0, grid.rho.size() / thread_count);
  for (auto& worker : workers) worker.join();

  const std::size_t primitive_count = wfx.primitives.size();
  std::vector<std::vector<Real>> density_matrix(
      primitive_count, std::vector<Real>(primitive_count, 0.0));
  for (const auto& orbital : wfx.orbitals) {
    for (std::size_t i : orbital.nonzero_primitives) {
      for (std::size_t j : orbital.nonzero_primitives) {
        density_matrix[i][j] +=
            orbital.occupation * orbital.coefficients[i] * orbital.coefficients[j];
      }
    }
  }

  std::vector<Real> analytic_core_electrons(wfx.system.size(), 0.0);
  const bool closed_shell = std::all_of(
      wfx.orbitals.begin(), wfx.orbitals.end(),
      [](const WfxOrbital& orbital) { return orbital.spin == WfxSpinType::ClosedShell; });
  const Real core_alpha_cutoff = options.core_alpha_cutoff >= 0.0
                                     ? options.core_alpha_cutoff
                                     : (closed_shell ? 8.0 : 5.0);
  for (std::size_t first = 0; first < primitive_count; ++first) {
    for (std::size_t second = first; second < primitive_count; ++second) {
      const auto& left = wfx.primitives[first];
      const auto& right = wfx.primitives[second];
      if (left.exponent + right.exponent <= core_alpha_cutoff) continue;
      const Real coefficient = first == second ? density_matrix[first][second]
                                                : 2.0 * density_matrix[first][second];
      if (std::abs(coefficient) < 1e-14) continue;
      const Real contribution =
          coefficient * gaussian_product_overlap(
                            left, right, wfx.system.R[left.center],
                            wfx.system.R[right.center]);
      if (left.center == right.center) {
        analytic_core_electrons[left.center] += contribution;
      } else {
        const Real left_weight = std::pow(left.exponent, 10) /
                                 (std::pow(left.exponent, 10) + std::pow(right.exponent, 10));
        analytic_core_electrons[left.center] += contribution * left_weight;
        analytic_core_electrons[right.center] += contribution * (1.0 - left_weight);
      }
    }
  }
  wfx.system.core_population = analytic_core_electrons;
  wfx.system.n_core.resize(wfx.system.size());
  for (std::size_t atom = 0; atom < wfx.system.size(); ++atom) {
    wfx.system.n_core[atom] = static_cast<int>(std::lround(analytic_core_electrons[atom]));
  }
  wfx.system.provenance["analytic_core_electrons"] = "primitive-pair-overlap";
  grid.metadata["wfx_core_alpha_cutoff"] = std::to_string(core_alpha_cutoff);

  auto primitive_value = [&](std::size_t primitive, const Vec3& point) {
    const auto& data = wfx.primitives[primitive];
    const Vec3& center = wfx.system.R[data.center];
    const Real dx = point[0] - center[0];
    const Real dy = point[1] - center[1];
    const Real dz = point[2] - center[2];
    return integer_power(dx, data.powers[0]) * integer_power(dy, data.powers[1]) *
           integer_power(dz, data.powers[2]) *
           std::exp(-data.exponent * (dx * dx + dy * dy + dz * dz));
  };

  constexpr Real analytic_alpha_cutoff = 20.0;
  const Real half_spacing = 0.5 * options.spacing;
  struct AnalyticPair {
    std::size_t first = 0;
    std::size_t second = 0;
    Real coefficient = 0.0;
    std::array<long long, 3> lower_index{};
    std::array<long long, 3> upper_index{};
  };
  std::vector<AnalyticPair> analytic_pairs;
  for (std::size_t first = 0; first < primitive_count; ++first) {
    for (std::size_t second = first; second < primitive_count; ++second) {
      const Real coefficient = first == second ? density_matrix[first][second]
                                                : 2.0 * density_matrix[first][second];
      if (std::abs(coefficient) < 1e-14) continue;
      const auto& left = wfx.primitives[first];
      const auto& right = wfx.primitives[second];
      const Real alpha_sum = left.exponent + right.exponent;
      if (alpha_sum <= analytic_alpha_cutoff) continue;
      const Vec3& left_center = wfx.system.R[left.center];
      const Vec3& right_center = wfx.system.R[right.center];
      Vec3 product_center{};
      for (std::size_t axis = 0; axis < 3; ++axis) {
        product_center[axis] =
            (left.exponent * left_center[axis] + right.exponent * right_center[axis]) /
            alpha_sum;
      }
      const int total_power = left.powers[0] + left.powers[1] + left.powers[2] +
                              right.powers[0] + right.powers[1] + right.powers[2];
      const Real radius = (8.0 + 2.0 * static_cast<Real>(total_power)) /
                          std::sqrt(alpha_sum);
      std::array<long long, 3> lower_index{};
      std::array<long long, 3> upper_index{};
      for (std::size_t axis = 0; axis < 3; ++axis) {
        lower_index[axis] = std::max<long long>(
            0, static_cast<long long>(std::floor(
                   (product_center[axis] - radius - grid.origin[axis]) / options.spacing)) - 1);
        upper_index[axis] = std::min<long long>(
            static_cast<long long>(grid.shape[axis]) - 1,
            static_cast<long long>(std::ceil(
                (product_center[axis] + radius - grid.origin[axis]) / options.spacing)) + 1);
      }
      analytic_pairs.push_back(
          AnalyticPair{first, second, coefficient, lower_index, upper_index});
    }
  }

  auto correct_range = [&](std::size_t begin, std::size_t end) {
    for (const auto& pair : analytic_pairs) {
      const auto& left = wfx.primitives[pair.first];
      const auto& right = wfx.primitives[pair.second];
      const Vec3& left_center = wfx.system.R[left.center];
      const Vec3& right_center = wfx.system.R[right.center];
      for (long long i = pair.lower_index[0]; i <= pair.upper_index[0]; ++i) {
        for (long long j = pair.lower_index[1]; j <= pair.upper_index[1]; ++j) {
          for (long long k = pair.lower_index[2]; k <= pair.upper_index[2]; ++k) {
            const std::size_t target = (static_cast<std::size_t>(i) * grid.shape[1] +
                                        static_cast<std::size_t>(j)) *
                                           grid.shape[2] +
                                       static_cast<std::size_t>(k);
            if (target < begin || target >= end) continue;
            const Vec3 point = grid.point(static_cast<std::size_t>(i),
                                          static_cast<std::size_t>(j),
                                          static_cast<std::size_t>(k));
            const Real point_value = pair.coefficient * primitive_value(pair.first, point) *
                                     primitive_value(pair.second, point);
            const Vec3 lower{point[0] - half_spacing, point[1] - half_spacing,
                             point[2] - half_spacing};
            const Vec3 upper{point[0] + half_spacing, point[1] + half_spacing,
                             point[2] + half_spacing};
            const Real voxel_value =
                pair.coefficient * gaussian_product_voxel_integral(
                                       left, right, left_center, right_center, lower, upper) /
                grid.volume_element;
            grid.rho[target] += voxel_value - point_value;
          }
        }
      }
    }
  };
  std::vector<std::thread> correction_workers;
  correction_workers.reserve(thread_count - 1);
  for (std::size_t thread = 1; thread < thread_count; ++thread) {
    const std::size_t begin = grid.rho.size() * thread / thread_count;
    const std::size_t end = grid.rho.size() * (thread + 1) / thread_count;
    correction_workers.emplace_back(correct_range, begin, end);
  }
  correct_range(0, grid.rho.size() / thread_count);
  for (auto& worker : correction_workers) worker.join();
  grid.validate();
  return grid;
}

}  // namespace densityforge
