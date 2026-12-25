#include "densityforge/cube.hpp"
#include "densityforge/ddec6.hpp"
#include "densityforge/reference.hpp"
#include "densityforge/stockholder.hpp"
#include "densityforge/types.hpp"
#include "densityforge/vasp.hpp"
#include "densityforge/wfx.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace {

void print_usage() {
  std::cout
      << "DensityForge - native C++ density partitioning\n\n"
      << "Usage:\n"
      << "  densityforge version\n"
      << "  densityforge reference inspect --path DIR\n"
      << "  densityforge stockholder INPUT.cube --ref DIR [--output FILE]\n"
      << "      [--localized-power N] [--net-charge Q] [--periodic]\n"
      << "      [--valence --core-electrons 2,0,0] [--normalize-uncovered]\n"
      << "      [--normalize-charge] [--backend cpu|cuda]\n"
      << "  densityforge ddec6 INPUT.cube --ref DIR [--output FILE]\n"
      << "      [--net-charge Q] [--periodic] [--valence --core-electrons 2,0,0]\n"
      << "      [--max-iterations N] [--reshape chargemol|qp] [--backend cpu|cuda]\n"
      << "  densityforge ddec6 INPUT.wfx --ref DIR [--output FILE]\n"
      << "      [--grid-spacing BOHR] [--grid-padding BOHR] [--wfx-core-cutoff ALPHA] [--threads N]\n"
      << "  densityforge ddec6 VASP_DIR --ref DIR [--output FILE]\n"
      << "  densityforge analyze INPUT.cube --mode exact --ref DIR [--output FILE]\n";
}

std::map<std::string, std::string> parse_options(int argc, char** argv, int start) {
  std::map<std::string, std::string> options;
  for (int i = start; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--periodic" || key == "--valence" || key == "--normalize-uncovered" ||
        key == "--normalize-charge") {
      options[key] = "true";
      continue;
    }
    if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
      throw densityforge::Error("invalid argument: " + key);
    }
    options[key] = argv[++i];
  }
  return options;
}

std::string json_escape(const std::string& value) {
  std::ostringstream out;
  for (char c : value) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default: out << c; break;
    }
  }
  return out.str();
}

densityforge::ExecutionBackend parse_backend(
    const std::map<std::string, std::string>& options) {
  const auto it = options.find("--backend");
  if (it == options.end() || it->second == "cpu") {
    return densityforge::ExecutionBackend::Cpu;
  }
  if (it->second == "cuda") return densityforge::ExecutionBackend::Cuda;
  throw densityforge::Error("--backend must be cpu or cuda");
}

densityforge::CubeData load_cube_with_core(
    const std::string& path, const std::map<std::string, std::string>& options,
    const densityforge::ReferenceLibrary& library) {
  densityforge::CubeReadOptions cube_options;
  if (const auto it = options.find("--net-charge"); it != options.end()) {
    cube_options.total_charge = std::stod(it->second);
  }
  if (options.find("--periodic") != options.end()) {
    cube_options.periodic = true;
    cube_options.infer_cell_from_grid = true;
  }
  auto cube = densityforge::read_cube(path, cube_options);
  if (options.find("--valence") != options.end()) {
    const auto core = options.find("--core-electrons");
    if (core == options.end()) {
      throw densityforge::Error("--valence requires --core-electrons");
    }
    cube.system.density_kind = densityforge::DensityKind::PseudoValence;
    cube.system.n_core.clear();
    std::stringstream core_stream(core->second);
    std::string token;
    while (std::getline(core_stream, token, ',')) {
      cube.system.n_core.push_back(std::stoi(token));
    }
    if (cube.system.n_core.size() != cube.system.size()) {
      throw densityforge::Error("core-electron count does not match atom count");
    }
    const auto reconstruction = densityforge::reconstruct_core_density(
        cube.system, cube.grid, library);
    cube.grid.metadata["core_reconstruction_added_electrons"] =
        std::to_string(reconstruction.added_electrons);
    cube.system.provenance["core_reconstruction_added_electrons"] =
        std::to_string(reconstruction.added_electrons);
  }
  return cube;
}

bool has_wfx_extension(const std::string& path) {
  std::string extension = std::filesystem::path(path).extension().string();
  for (char& c : extension) c = static_cast<char>(std::tolower(c));
  return extension == ".wfx";
}

densityforge::CubeData load_input(const std::string& path,
                                  const std::map<std::string, std::string>& options,
                                  const densityforge::ReferenceLibrary& library) {
  if (std::filesystem::is_directory(path)) {
    if (options.find("--periodic") != options.end() ||
        options.find("--valence") != options.end() ||
        options.find("--core-electrons") != options.end()) {
      throw densityforge::Error("VASP directory input already supplies PBC and POTCAR core metadata");
    }
    densityforge::Real net_charge = 0.0;
    if (const auto it = options.find("--net-charge"); it != options.end()) {
      net_charge = std::stod(it->second);
    }
    return densityforge::load_vasp_directory(path, library, net_charge);
  }
  if (!has_wfx_extension(path)) return load_cube_with_core(path, options, library);
  if (options.find("--periodic") != options.end() ||
      options.find("--valence") != options.end()) {
    throw densityforge::Error("WFX first version supports only nonperiodic all-electron input");
  }
  auto wfx = densityforge::read_wfx(path);
  densityforge::WfxGridOptions grid_options;
  if (const auto it = options.find("--grid-spacing"); it != options.end()) {
    grid_options.spacing = std::stod(it->second);
  }
  if (const auto it = options.find("--grid-padding"); it != options.end()) {
    grid_options.padding = std::stod(it->second);
  }
  if (const auto it = options.find("--wfx-core-cutoff"); it != options.end()) {
    grid_options.core_alpha_cutoff = std::stod(it->second);
  }
  if (const auto it = options.find("--threads"); it != options.end()) {
    grid_options.threads = std::stoi(it->second);
  }
  if (const auto it = options.find("--net-charge"); it != options.end()) {
    if (std::abs(std::stod(it->second) - wfx.system.total_charge) > 1e-12) {
      throw densityforge::Error("--net-charge conflicts with WFX Net Charge");
    }
  }
  auto grid = densityforge::wfx_density_grid(wfx, grid_options);
  return {wfx.system, std::move(grid)};
}

void write_result_json(const densityforge::PartitionResult& result,
                       const densityforge::System& system,
                       const densityforge::DensityGrid& grid,
                       std::ostream& out) {
  out << std::setprecision(17);
  out << "{\n  \"algorithm\": \"stockholder\",\n";
  out << "  \"units\": {\"length\": \"bohr\", \"density\": \"e/bohr^3\", \"charge\": \"e\"},\n";
  out << "  \"integrated_electrons\": " << grid.integrate() << ",\n";
  out << "  \"atoms\": [\n";
  for (std::size_t i = 0; i < system.size(); ++i) {
    out << "    {\"index\": " << i << ", \"Z\": " << system.Z[i]
        << ", \"population\": " << result.populations[i]
        << ", \"charge\": " << result.charges[i] << "}";
    out << (i + 1 == system.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"diagnostics\": {\n";
  bool first = true;
  for (const auto& [key, value] : result.diagnostics) {
    if (!first) out << ",\n";
    first = false;
    out << "    \"" << json_escape(key) << "\": " << value;
  }
  out << "\n  },\n  \"provenance\": {\n";
  first = true;
  for (const auto& [key, value] : result.provenance) {
    if (!first) out << ",\n";
    first = false;
    out << "    \"" << json_escape(key) << "\": \"" << json_escape(value) << "\"";
  }
  out << "\n  }\n}\n";
}

void write_vector_json(const std::vector<densityforge::Real>& values,
                       std::ostream& out) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ", ";
    out << values[i];
  }
  out << ']';
}

void write_matrix_json(const std::vector<std::vector<densityforge::Real>>& values,
                       std::ostream& out) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ", ";
    write_vector_json(values[i], out);
  }
  out << ']';
}

void write_ddec6_json(const densityforge::Ddec6Result& result,
                      const densityforge::System& system,
                      const densityforge::DensityGrid& grid,
                      std::ostream& out) {
  out << std::setprecision(17);
  out << "{\n  \"algorithm\": \"ddec6\",\n";
  out << "  \"units\": {\"length\": \"bohr\", \"density\": \"e/bohr^3\", \"charge\": \"e\"},\n";
  out << "  \"integrated_electrons\": " << grid.integrate() << ",\n";
  out << "  \"atoms\": [\n";
  for (std::size_t i = 0; i < system.size(); ++i) {
    out << "    {\"index\": " << i << ", \"Z\": " << system.Z[i]
        << ", \"population\": " << result.partition.populations[i]
        << ", \"charge\": " << result.partition.charges[i] << "}";
    out << (i + 1 == system.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"diagnostics\": {\n";
  bool first = true;
  for (const auto& [key, value] : result.partition.diagnostics) {
    if (!first) out << ",\n";
    first = false;
    out << "    \"" << json_escape(key) << "\": " << value;
  }
  out << "\n  },\n  \"provenance\": {\n";
  first = true;
  for (const auto& [key, value] : result.partition.provenance) {
    if (!first) out << ",\n";
    first = false;
    out << "    \"" << json_escape(key) << "\": \"" << json_escape(value) << "\"";
  }
  out << "\n  },\n  \"hirshfeld_charges\": ";
  write_vector_json(result.hirshfeld_charges, out);
  out << ",\n  \"reference_charges_stage1\": ";
  write_vector_json(result.reference_charges_stage1, out);
  out << ",\n  \"reference_charges_stage2\": ";
  write_vector_json(result.reference_charges_stage2, out);
  out << ",\n  \"stage_traces\": [\n";
  for (std::size_t i = 0; i < result.stage_traces.size(); ++i) {
    const auto& trace = result.stage_traces[i];
    out << "    {\"iteration\": " << trace.iteration << ", \"charges\": ";
    write_vector_json(trace.charges, out);
    out << ", \"reference_charges\": ";
    write_vector_json(trace.reference_charges, out);
    out << ", \"diagnostics\": {";
    first = true;
    for (const auto& [key, value] : trace.diagnostics) {
      if (!first) out << ", ";
      first = false;
      out << "\"" << json_escape(key) << "\": " << value;
    }
    out << "}}";
    out << (i + 1 == result.stage_traces.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"final_profiles\": ";
  write_matrix_json(result.final_profiles, out);
  out << ",\n  \"radial_density\": ";
  write_matrix_json(result.partition.radial_density, out);
  out << "\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      print_usage();
      return 0;
    }
    const std::string command = argv[1];
    if (command == "version") {
      std::cout << "densityforge 0.1.0\n";
      return 0;
    }
    if (command == "reference" && argc >= 3 && std::string(argv[2]) == "inspect") {
      const auto options = parse_options(argc, argv, 3);
      const auto path = options.find("--path");
      if (path == options.end()) {
        throw densityforge::Error("reference inspect requires --path");
      }
      const auto library = densityforge::load_chargemol_reference(path->second);
      std::map<int, std::vector<int>> by_element;
      for (const auto& [key, profile] : library.profiles) {
        by_element[key.first].push_back(key.second);
      }
      std::cout << "profiles=" << library.profiles.size() << "\n";
      std::cout << "core_profiles=" << library.core_profiles.size() << "\n";
      std::cout << "elements=" << by_element.size() << "\n";
      std::cout << "digest=" << library.source_digest << "\n";
      for (const auto& [z, charges] : by_element) {
        std::cout << "Z=" << z << " charges=";
        for (std::size_t i = 0; i < charges.size(); ++i) {
          if (i) std::cout << ',';
          std::cout << charges[i];
        }
        std::cout << "\n";
      }
      return 0;
    }
    if ((command == "ddec6" || command == "analyze") && argc >= 3) {
      const auto options = parse_options(argc, argv, 3);
      if (command == "analyze") {
        const auto mode = options.find("--mode");
        if (mode == options.end() || mode->second != "exact") {
          throw densityforge::Error("analyze currently requires --mode exact");
        }
      }
      const auto ref = options.find("--ref");
      if (ref == options.end()) {
        throw densityforge::Error(command + " requires --ref");
      }
      const auto library = densityforge::load_chargemol_reference(ref->second);
      auto cube = load_input(argv[2], options, library);
      densityforge::Ddec6Options ddec6_options;
      ddec6_options.backend = parse_backend(options);
      if (const auto it = options.find("--max-iterations"); it != options.end()) {
        ddec6_options.max_iterations = std::stoi(it->second);
      }
      if (const auto it = options.find("--reshape"); it != options.end()) {
        if (it->second == "chargemol") {
          ddec6_options.monotonic_reshape_mode =
              densityforge::MonotonicReshapeMode::ChargemolCompatible;
        } else if (it->second == "qp") {
          ddec6_options.monotonic_reshape_mode =
              densityforge::MonotonicReshapeMode::ExactQp;
        } else {
          throw densityforge::Error("--reshape must be chargemol or qp");
        }
      }
      auto result = densityforge::ddec6_partition(
          cube.system, cube.grid, library, ddec6_options);
      if (const auto it = cube.system.provenance.find("core_reconstruction_added_electrons");
          it != cube.system.provenance.end()) {
        result.partition.diagnostics["core_reconstruction_added_electrons"] =
            std::stod(it->second);
        result.partition.provenance["core_reconstruction"] =
            "chargemol-core-reference";
      }
      if (const auto it = options.find("--output"); it != options.end()) {
        std::ofstream output(it->second);
        if (!output) {
          throw densityforge::Error("cannot write output: " + it->second);
        }
        write_ddec6_json(result, cube.system, cube.grid, output);
      } else {
        write_ddec6_json(result, cube.system, cube.grid, std::cout);
      }
      return 0;
    }
    if (command == "stockholder" && argc >= 3) {
      const auto options = parse_options(argc, argv, 3);
      const auto ref = options.find("--ref");
      if (ref == options.end()) {
        throw densityforge::Error("stockholder requires --ref");
      }
      const auto library = densityforge::load_chargemol_reference(ref->second);
      auto cube = load_input(argv[2], options, library);
      densityforge::StockholderOptions stockholder_options;
      stockholder_options.backend = parse_backend(options);
      if (const auto it = options.find("--localized-power"); it != options.end()) {
        stockholder_options.localized_power = std::stod(it->second);
      }
      if (options.find("--normalize-uncovered") != options.end()) {
        stockholder_options.uncovered_policy =
            densityforge::UncoveredDensityPolicy::NormalizeToIntegrated;
      }
      if (options.find("--normalize-charge") != options.end()) {
        densityforge::Real expected = -cube.system.total_charge;
        for (std::size_t atom = 0; atom < cube.system.size(); ++atom) {
          const int core = cube.system.n_core.empty() ? 0 : cube.system.n_core[atom];
          expected += cube.system.density_kind == densityforge::DensityKind::PseudoValence
                          ? static_cast<densityforge::Real>(cube.system.Z[atom] - core)
                          : static_cast<densityforge::Real>(cube.system.Z[atom]);
        }
        stockholder_options.target_electrons = expected;
      }
      auto result = densityforge::stockholder_partition(
          cube.system, cube.grid, library, stockholder_options);
      if (const auto it = cube.system.provenance.find("core_reconstruction_added_electrons");
          it != cube.system.provenance.end()) {
        result.diagnostics["core_reconstruction_added_electrons"] =
            std::stod(it->second);
        result.provenance["core_reconstruction"] = "chargemol-core-reference";
      }
      if (const auto it = options.find("--output"); it != options.end()) {
        std::ofstream output(it->second);
        if (!output) {
          throw densityforge::Error("cannot write output: " + it->second);
        }
        write_result_json(result, cube.system, cube.grid, output);
      } else {
        write_result_json(result, cube.system, cube.grid, std::cout);
      }
      return 0;
    }
    print_usage();
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
