#include "densityforge/reference.hpp"

#include "densityforge/geometry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <regex>
#include <sstream>

namespace densityforge {
namespace {

constexpr Real kBohrPerAngstrom = 1.8897259886;
constexpr Real kPi = 3.141592653589793238462643383279502884;

std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::string lowercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

void update_fnv(std::uint64_t& hash, const std::string& text) {
  for (unsigned char c : text) {
    hash ^= static_cast<std::uint64_t>(c);
    hash *= 1099511628211ULL;
  }
}

std::vector<Real> shell_volumes(Real cutoff_bohr, std::size_t nshells) {
  const Real dr = cutoff_bohr / static_cast<Real>(nshells);
  std::vector<Real> volume(nshells);
  for (std::size_t k = 0; k < nshells; ++k) {
    const Real outer = static_cast<Real>(k + 1);
    const Real inner = static_cast<Real>(k);
    volume[k] = (4.0 * kPi / 3.0) * (outer * outer * outer - inner * inner * inner) *
                dr * dr * dr;
  }
  return volume;
}

std::vector<Real> prepare_profile(std::vector<Real> density, int electrons,
                                  Real cutoff_bohr) {
  const std::size_t nshells = density.size();
  if (nshells == 0 || cutoff_bohr <= 0.0) {
    throw Error("invalid reference profile dimensions");
  }
  const auto volume = shell_volumes(cutoff_bohr, nshells);

  for (std::size_t k = 1; k < nshells; ++k) {
    density[k] = std::max(density[k], 1e-16);
  }
  Real summed = 0.0;
  for (std::size_t k = 1; k < nshells; ++k) {
    summed += volume[k] * density[k];
  }
  density[0] = std::max((static_cast<Real>(electrons) - summed) / volume[0], 1e-16);

  Real running = 1e-16;
  summed = 0.0;
  for (std::size_t k = nshells; k-- > 0;) {
    running = std::max(running, density[k]);
    density[k] = running;
    summed += volume[k] * density[k];
  }
  if (!(summed > 0.0)) {
    throw Error("reference profile has zero normalization");
  }
  const Real normalization = static_cast<Real>(electrons) / summed;
  for (Real& value : density) {
    value = std::max(value * normalization, 1e-16);
  }
  return density;
}

struct ParsedReference {
  RadialProfile profile;
  std::string raw_text;
};

ParsedReference parse_reference_file(const std::filesystem::path& path, bool prepare) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw Error("cannot open reference file: " + path.string());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  std::string raw = buffer.str();

  std::istringstream text(raw);
  std::map<std::string, std::string> header;
  std::string line;
  bool found_density = false;
  while (std::getline(text, line)) {
    const std::string cleaned = lowercase(trim(line));
    if (cleaned == "density in atomic units:") {
      found_density = true;
      break;
    }
    const auto equal = line.find('=');
    if (equal != std::string::npos) {
      header[lowercase(trim(line.substr(0, equal)))] = trim(line.substr(equal + 1));
    }
  }
  if (!found_density) {
    throw Error("reference file missing density marker: " + path.string());
  }

  const auto require = [&](const std::string& key) -> std::string {
    const auto it = header.find(key);
    if (it == header.end()) {
      throw Error("reference file missing header key '" + key + "': " + path.string());
    }
    return it->second;
  };

  RadialProfile profile;
  profile.atomic_number = std::stoi(require("atomic number"));
  profile.electron_count = std::stoi(require("electron count"));
  profile.charge = profile.atomic_number - profile.electron_count;
  const Real cutoff_pm = std::stod(require("cutoff radius (picometer)"));
  profile.cutoff_bohr = (cutoff_pm / 100.0) * kBohrPerAngstrom;
  const int nshells = std::stoi(require("number of shells"));
  if (nshells <= 0) {
    throw Error("reference file has invalid shell count");
  }
  profile.shell_density.resize(static_cast<std::size_t>(nshells));
  for (Real& value : profile.shell_density) {
    if (!(text >> value)) {
      throw Error("reference file has too few density values: " + path.string());
    }
  }
  profile.raw_shell_density = profile.shell_density;
  if (prepare) {
    profile.shell_density = prepare_profile(std::move(profile.shell_density),
                                            profile.electron_count, profile.cutoff_bohr);
  }
  profile.source_path = path.string();
  return {std::move(profile), std::move(raw)};
}

}  // namespace

ReferenceLibrary load_chargemol_reference(const std::filesystem::path& directory,
                                          const ReferenceLoadOptions& options) {
  if (!std::filesystem::is_directory(directory)) {
    throw Error("reference directory does not exist: " + directory.string());
  }

  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".txt") {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());

  const std::regex c2_pattern(R"(c2_([0-9]{3})_([0-9]{3})_([0-9]{3})_([0-9]{3})_([0-9]{3})\.txt)");
  const std::regex core_pattern(R"(core_([0-9]{3})_([0-9]{3})_([0-9]{3})_([0-9]{3})_([0-9]{3})\.txt)");
  ReferenceLibrary library;
  std::uint64_t digest = 1469598103934665603ULL;
  for (const auto& path : paths) {
    std::smatch match;
    const std::string filename = path.filename().string();
    const bool is_c2 = std::regex_match(filename, match, c2_pattern);
    const bool is_core = !is_c2 && std::regex_match(filename, match, core_pattern);
    if (!is_c2 && !is_core) {
      continue;
    }
    const int expected_z = std::stoi(match[1].str());
    const int expected_electrons = std::stoi(match[3].str());
    const int cutoff_pm = std::stoi(match[4].str());
    const int nshells = std::stoi(match[5].str());
    if (cutoff_pm != options.cutoff_pm || nshells != options.nshells) {
      continue;
    }
    ParsedReference parsed = parse_reference_file(path, is_c2);
    if (parsed.profile.atomic_number != expected_z ||
        parsed.profile.electron_count != expected_electrons) {
      throw Error("reference filename/header mismatch: " + path.string());
    }
    if (is_c2) {
      const auto key = std::make_pair(parsed.profile.atomic_number, parsed.profile.charge);
      if (!library.profiles.emplace(key, std::move(parsed.profile)).second) {
        throw Error("duplicate reference profile: " + filename);
      }
    } else {
      const auto key = std::make_pair(parsed.profile.atomic_number,
                                      parsed.profile.electron_count);
      if (!library.core_profiles.emplace(key, std::move(parsed.profile)).second) {
        throw Error("duplicate core reference profile: " + filename);
      }
    }
    update_fnv(digest, filename);
    update_fnv(digest, parsed.raw_text);
  }

  if (library.profiles.empty()) {
    throw Error("no Chargemol c2 reference profiles found in " + directory.string());
  }
  std::ostringstream digest_text;
  digest_text << "fnv1a64:" << std::hex << digest;
  library.source_digest = digest_text.str();
  return library;
}

std::vector<Real> oxidation_density(const ReferenceLibrary& reference,
                                    int atomic_number, int charge) {
  const auto charges = reference.charges_for(atomic_number);
  if (charges.empty()) {
    throw Error("no reference profiles for Z=" + std::to_string(atomic_number));
  }
  if (charge < charges.front() || charge > charges.back()) {
    throw Error("integer reference charge outside available range");
  }
  const int sign = charge < 0 ? -1 : 1;
  std::vector<Real> previous;
  for (int q = 0; sign > 0 ? q <= charge : q >= charge; q += sign) {
    const RadialProfile& profile = reference.at(atomic_number, q);
    const auto& raw = profile.raw_shell_density.empty() ? profile.shell_density
                                                        : profile.raw_shell_density;
    std::vector<Real> temp = prepare_profile(raw, atomic_number - q,
                                             profile.cutoff_bohr);
    if (q != 0) {
      const auto volume = shell_volumes(profile.cutoff_bohr, temp.size());
      Real integrated = 0.0;
      for (std::size_t k = 0; k < temp.size(); ++k) {
        integrated += temp[k] * volume[k];
      }
      for (int refine = 0; refine < 100; ++refine) {
        Real summed_delta = 0.0;
        Real delta_min = 0.0;
        for (std::size_t k = temp.size(); k-- > 0;) {
          delta_min = std::max(delta_min,
                               static_cast<Real>(sign) * (previous[k] - temp[k]));
          const Real shift = previous[k] - static_cast<Real>(sign) * delta_min -
                             temp[k];
          temp[k] += shift;
          summed_delta += shift * volume[k];
        }
        const Real denominator = integrated + summed_delta;
        if (denominator <= 0.0) {
          throw Error("invalid oxidation-density normalization");
        }
        for (Real& value : temp) {
          value *= integrated / denominator;
        }
        if (std::abs(summed_delta) < 1e-16) {
          break;
        }
      }
    }
    previous = std::move(temp);
  }
  return previous;
}

std::vector<Real> reference_density_for_charge(const ReferenceLibrary& reference,
                                               int atomic_number, Real charge) {
  const auto charges = reference.charges_for(atomic_number);
  if (charges.empty()) {
    throw Error("no reference profiles for Z=" + std::to_string(atomic_number));
  }
  const int nearest = static_cast<int>(std::round(charge));
  if (std::abs(charge - static_cast<Real>(nearest)) <= 1e-12 &&
      reference.has(atomic_number, nearest)) {
    return oxidation_density(reference, atomic_number, nearest);
  }
  if (charge >= static_cast<Real>(charges.front()) &&
      charge <= static_cast<Real>(charges.back())) {
    const int upper_charge = static_cast<int>(std::ceil(charge));
    const int lower_charge = upper_charge - 1;
    auto lower = oxidation_density(reference, atomic_number, lower_charge);
    auto upper = oxidation_density(reference, atomic_number, upper_charge);
    const Real fraction = static_cast<Real>(upper_charge) - charge;
    for (std::size_t k = 0; k < lower.size(); ++k) {
      lower[k] = lower[k] * fraction + upper[k] * (1.0 - fraction);
    }
    return lower;
  }

  const int endpoint = charge < static_cast<Real>(charges.front()) ? charges.front()
                                                                    : charges.back();
  auto density = oxidation_density(reference, atomic_number, endpoint);
  const Real endpoint_electrons = static_cast<Real>(atomic_number - endpoint);
  if (endpoint_electrons <= 1e-10) {
    return std::vector<Real>(density.size(), 0.0);
  }
  const Real ratio = (static_cast<Real>(atomic_number) - charge) / endpoint_electrons;
  for (Real& value : density) {
    value *= ratio;
  }
  return density;
}

}  // namespace densityforge
