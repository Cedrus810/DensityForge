#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace densityforge::test {

struct TestCase {
  std::string name;
  void (*function)();
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct Registrar {
  Registrar(std::string name, void (*function)()) {
    registry().push_back({std::move(name), function});
  }
};

inline void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

inline void check_close(double actual, double expected, double tolerance,
                        const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    std::ostringstream out;
    out << message << ": actual=" << actual << " expected=" << expected
        << " tolerance=" << tolerance;
    throw std::runtime_error(out.str());
  }
}

template <typename Function>
inline void check_throws(Function&& function, const std::string& message) {
  try {
    function();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message + ": expected exception");
}

inline int run_all() {
  int failures = 0;
  for (const auto& test : registry()) {
    try {
      test.function();
      std::cout << "[PASS] " << test.name << "\n";
    } catch (const std::exception& error) {
      ++failures;
      std::cout << "[FAIL] " << test.name << ": " << error.what() << "\n";
    }
  }
  std::cout << "tests=" << registry().size() << " failures=" << failures << "\n";
  return failures == 0 ? 0 : 1;
}

}  // namespace densityforge::test

#define DF_TEST(name)                                                      \
  static void name();                                                      \
  static ::densityforge::test::Registrar registrar_##name(#name, name);     \
  static void name()
