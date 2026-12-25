#pragma once

#include "densityforge/reshaping.hpp"

#include <vector>

namespace densityforge::detail {

enum class TailFirstBranch { Zero, Raw, Upper };

struct TailReshapeDetails {
  ReshapeResult result;
  Real coefficient = 0.0;
  Real first_integral = 0.0;
  Real second_integral = 0.0;
  Real root_residual = 0.0;
  bool bracketed = false;
  std::vector<TailFirstBranch> first_branch;
  std::vector<bool> second_lower_active;
  std::vector<Real> first_stage;
  std::vector<Real> second_stage;
};

[[nodiscard]] TailReshapeDetails tail_exponential_reshape_details(
    const std::vector<Real>& density, const std::vector<Real>& first_exp,
    const std::vector<Real>& second_exp, const std::vector<Real>& weight);

}  // namespace densityforge::detail
