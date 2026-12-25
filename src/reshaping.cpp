#include "densityforge/reshaping.hpp"

#include "reshaping_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace densityforge {
namespace {

constexpr Real kTolerance = 1e-10;

Real integrate(const std::vector<Real>& density,
               const std::vector<Real>& weight) {
  Real sum = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    sum += density[k] * weight[k];
  }
  return sum;
}

std::vector<Real> constrained_profile(const std::vector<Real>& base,
                                      const std::vector<Real>& sqrt_base,
                                      Real coefficient,
                                      const std::vector<Real>& weight,
                                      const std::vector<Real>* decay) {
  std::vector<Real> result(base.size());
  for (std::size_t k = 0; k < base.size(); ++k) {
    result[k] = base[k] + coefficient * sqrt_base[k];
  }
  result[0] = std::max(result[0], 0.0);
  Real previous = result[0];
  for (std::size_t k = 1; k < result.size(); ++k) {
    result[k] = std::max(result[k], 0.0);
    if (weight[k] > 0.0 && previous > 0.0) {
      const Real limit = decay == nullptr ? previous : previous * (*decay)[k];
      result[k] = std::min(result[k], limit);
    }
    previous = result[k];
  }
  return result;
}

Real target_coefficient(Real e1, Real e3, Real e5) {
  const Real m = 2.0 - 4.0 * (e1 - e3) / (e1 - e5);
  if (std::abs(m) < kTolerance) {
    return e1 / (e1 - e5);
  }
  const Real t = e1 / (e1 - e5);
  return (m - 1.0 + std::sqrt((1.0 - m) * (1.0 - m) + 4.0 * m * t)) /
         (2.0 * m);
}

}  // namespace

ReshapeResult monotonic_decay_reshape(const std::vector<Real>& density,
                                      const std::vector<Real>& weight) {
  if (density.empty() || density.size() != weight.size()) {
    throw Error("invalid monotonic reshape input");
  }
  ReshapeResult result;
  result.density = density;
  std::vector<Real> sqrt_density(density.size());
  Real weighted_points = 0.0;
  Real first_integral = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    sqrt_density[k] = std::sqrt(density[k]);
    weighted_points += sqrt_density[k] * weight[k];
    first_integral += density[k] * weight[k];
  }
  if (weighted_points < kTolerance || first_integral < kTolerance) {
    return result;
  }

  auto evaluate = [&](Real coefficient) {
    auto candidate = constrained_profile(density, sqrt_density, coefficient, weight,
                                         nullptr);
    return std::make_pair(std::move(candidate),
                          first_integral - integrate(candidate, weight));
  };

  auto initial = evaluate(0.0);
  result.density = std::move(initial.first);
  Real e1 = initial.second;
  if (e1 < kTolerance) {
    return result;
  }

  Real a1 = 0.0;
  Real a5 = 0.0;
  Real e5 = 0.0;
  bool bracketed = false;
  for (int step = 0; step < 50; ++step) {
    const Real a2 = 2.0 * a1 + e1 / weighted_points;
    auto trial = evaluate(a2);
    Real e2 = trial.second;
    if (e2 > 0.0) {
      a1 = a2;
      e1 = e2;
      result.density = std::move(trial.first);
    } else {
      a5 = a2;
      e5 = e2;
      result.density = std::move(trial.first);
      bracketed = true;
      break;
    }
  }
  if (!bracketed) {
    return result;
  }

  for (int trial_num = 1; trial_num <= 50; ++trial_num) {
    if (std::abs(e5 - e1) < kTolerance) {
      break;
    }
    result.iterations = trial_num;
    const Real a3 = 0.5 * (a1 + a5);
    auto trial3 = evaluate(a3);
    Real e3 = trial3.second;
    result.density = std::move(trial3.first);
    if (std::abs(e3) < kTolerance) {
      break;
    }

    const Real ratio = target_coefficient(e1, e3, e5);
    const Real a4 = a1 + (a5 - a1) * ratio;
    auto trial4 = evaluate(a4);
    Real e4 = trial4.second;
    result.density = std::move(trial4.first);
    if (std::abs(e4) < kTolerance) {
      break;
    }

    Real a2 = 0.0;
    if (e3 > 0.0 && e4 > 0.0) {
      if (3.0 * std::abs(e5) < std::abs(e4)) {
        a2 = a5 + (a5 - a4) * (2.0 * e5) / (e4 - e5);
      } else if (3.0 * std::abs(e4) < std::abs(e5)) {
        a2 = a4 + (a5 - a4) * (2.0 * e4) / (e4 - e5);
      } else {
        a2 = 0.5 * (a4 + a5);
      }
    } else if (e3 > 0.0 && e4 <= 0.0) {
      if (3.0 * std::abs(e3) < std::abs(e4)) {
        a2 = a3 + (a4 - a3) * (2.0 * e3) / (e3 - e4);
      } else if (3.0 * std::abs(e4) < std::abs(e3)) {
        a2 = a4 + (a4 - a3) * (2.0 * e4) / (e3 - e4);
      } else {
        a2 = 0.5 * (a4 + a3);
      }
    } else if (e3 <= 0.0 && e4 > 0.0) {
      if (3.0 * std::abs(e3) < std::abs(e4)) {
        a2 = a3 + (a3 - a4) * (2.0 * e3) / (e4 - e3);
      } else if (3.0 * std::abs(e4) < std::abs(e3)) {
        a2 = a4 + (a3 - a4) * (2.0 * e4) / (e4 - e3);
      } else {
        a2 = 0.5 * (a3 + a4);
      }
    } else {
      if (3.0 * std::abs(e1) < std::abs(e4)) {
        a2 = a1 + (a4 - a1) * (2.0 * e1) / (e1 - e4);
      } else if (3.0 * std::abs(e4) < std::abs(e1)) {
        a2 = a4 + (a4 - a1) * (2.0 * e4) / (e1 - e4);
      } else {
        a2 = 0.5 * (a4 + a1);
      }
    }

    auto trial2 = evaluate(a2);
    Real e2 = trial2.second;
    result.density = std::move(trial2.first);
    if (std::abs(e2) < kTolerance) {
      break;
    }
    if (e2 > 0.0) {
      a1 = a2;
      e1 = e2;
    } else {
      a5 = a2;
      e5 = e2;
    }
    if (e3 > 0.0) {
      a1 = std::max(a3, a1);
      e1 = std::min(e3, e1);
    } else {
      a5 = std::min(a3, a5);
      e5 = std::max(e3, e5);
    }
    if (e4 > 0.0) {
      a1 = std::max(a4, a1);
      e1 = std::min(e4, e1);
    } else {
      a5 = std::min(a4, a5);
      e5 = std::max(e4, e5);
    }
  }
  result.integral_error = first_integral - integrate(result.density, weight);
  return result;
}

ReshapeResult monotonic_decay_reshape_qp(const std::vector<Real>& density,
                                         const std::vector<Real>& weight) {
  if (density.empty() || density.size() != weight.size()) {
    throw Error("invalid monotonic QP reshape input");
  }
  Real target = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    if (!(density[k] >= 0.0) || !(weight[k] >= 0.0) ||
        !std::isfinite(density[k]) || !std::isfinite(weight[k])) {
      throw Error("monotonic QP reshape requires nonnegative finite density and weight");
    }
    target += density[k] * weight[k];
  }
  if (!(target > 0.0)) {
    throw Error("monotonic QP reshape requires a positive target integral");
  }

  struct Block {
    std::size_t first = 0;
    std::size_t last = 0;
    Real curvature = 0.0;
    Real weighted_density = 0.0;
    bool forced_zero = false;
  };
  const Real infinity = std::numeric_limits<Real>::infinity();
  auto block_mean = [](const Block& block) {
    return block.forced_zero ? 0.0 : block.weighted_density / block.curvature;
  };

  std::vector<std::size_t> active_indices;
  std::vector<Block> blocks;
  blocks.reserve(density.size());
  for (std::size_t k = 0; k < density.size(); ++k) {
    if (weight[k] == 0.0) continue;
    active_indices.push_back(k);
    const bool forced_zero = density[k] == 0.0;
    const Real curvature = forced_zero ? infinity : weight[k] / density[k];
    const std::size_t position = active_indices.size() - 1;
    blocks.push_back(Block{position, position, curvature, weight[k], forced_zero});
    while (blocks.size() > 1) {
      const Block& right = blocks.back();
      const Block& left = blocks[blocks.size() - 2];
      const Real left_mean = block_mean(left);
      const Real right_mean = block_mean(right);
      if (left_mean >= right_mean) break;
      const bool forced_zero = left.forced_zero || right.forced_zero;
      Block merged{left.first, right.last,
                   forced_zero ? infinity : left.curvature + right.curvature,
                   left.weighted_density + right.weighted_density, forced_zero};
      blocks.pop_back();
      blocks.back() = merged;
    }
  }

  ReshapeResult result;
  result.density.resize(density.size());
  Real projected_integral = 0.0;
  for (const Block& block : blocks) {
    const Real mean = block_mean(block);
    for (std::size_t position = block.first; position <= block.last; ++position) {
      const std::size_t k = active_indices[position];
      result.density[k] = mean;
      projected_integral += mean * weight[k];
    }
  }
  if (!(projected_integral > 0.0)) {
    throw Error("monotonic QP reshape has zero projected integral");
  }
  const Real scale = target / projected_integral;
  for (std::size_t k : active_indices) result.density[k] *= scale;

  for (std::size_t k = 0; k < density.size(); ++k) {
    if (weight[k] != 0.0) continue;
    const Real* right = nullptr;
    for (std::size_t active : active_indices) {
      if (active > k) {
        right = &result.density[active];
        break;
      }
    }
    result.density[k] = right != nullptr ? *right : 0.0;
  }
  result.iterations = static_cast<int>(blocks.size());
  result.integral_error = target - integrate(result.density, weight);
  return result;
}

namespace detail {

TailReshapeDetails tail_exponential_reshape_details(
    const std::vector<Real>& density, const std::vector<Real>& first_exp,
    const std::vector<Real>& second_exp, const std::vector<Real>& weight) {
  if (density.empty() || density.size() != weight.size() ||
      density.size() != first_exp.size() || density.size() != second_exp.size()) {
    throw Error("invalid tail reshape input");
  }
  TailReshapeDetails details;
  auto& result = details.result;
  result.density = density;
  Real coefficient = 0.0;
  std::vector<Real> sqrt_density(density.size());
  Real weighted_points = 0.0;
  Real first_integral = 0.0;
  for (std::size_t k = 0; k < density.size(); ++k) {
    sqrt_density[k] = std::sqrt(density[k]);
    weighted_points += sqrt_density[k] * weight[k];
    first_integral += density[k] * weight[k];
  }
  if (weighted_points < kTolerance || first_integral < kTolerance) {
    details.first_integral = first_integral;
    return details;
  }

  auto evaluate = [&](Real coefficient) {
    auto candidate = constrained_profile(density, sqrt_density, coefficient, weight,
                                         &first_exp);
    return std::make_pair(std::move(candidate),
                          first_integral - integrate(candidate, weight));
  };

  auto initial = evaluate(0.0);
  result.density = std::move(initial.first);
  coefficient = 0.0;
  Real e1 = initial.second;
  if (e1 < kTolerance) {
    details.first_integral = first_integral;
    return details;
  }

  Real a1 = 0.0;
  Real a5 = 0.0;
  Real e5 = 0.0;
  bool bracketed = false;
  for (int step = 0; step < 50; ++step) {
    const Real a2 = 2.0 * a1 + e1 / weighted_points;
    auto trial = evaluate(a2);
    Real e2 = trial.second;
    if (e2 > 0.0) {
      a1 = a2;
      e1 = e2;
      result.density = std::move(trial.first);
      coefficient = a2;
    } else {
      a5 = a2;
      e5 = e2;
      result.density = std::move(trial.first);
      coefficient = a2;
      bracketed = true;
      break;
    }
  }
  if (!bracketed) {
    details.first_integral = first_integral;
    return details;
  }

  for (int trial_num = 1; trial_num <= 50; ++trial_num) {
    if (std::abs(e5 - e1) < kTolerance) {
      break;
    }
    result.iterations = trial_num;
    const Real a3 = 0.5 * (a1 + a5);
    auto trial3 = evaluate(a3);
    Real e3 = trial3.second;
    result.density = std::move(trial3.first);
    coefficient = a3;
    if (std::abs(e3) < kTolerance) {
      break;
    }

    const Real ratio = target_coefficient(e1, e3, e5);
    const Real a4 = a1 + (a5 - a1) * ratio;
    auto trial4 = evaluate(a4);
    Real e4 = trial4.second;
    result.density = std::move(trial4.first);
    coefficient = a4;
    if (std::abs(e4) < kTolerance) {
      break;
    }

    Real a2 = 0.0;
    if (e3 > 0.0 && e4 > 0.0) {
      if (3.0 * std::abs(e5) < std::abs(e4)) {
        a2 = a5 + (a5 - a4) * (2.0 * e5) / (e4 - e5);
      } else if (3.0 * std::abs(e4) < std::abs(e5)) {
        a2 = a4 + (a5 - a4) * (2.0 * e4) / (e4 - e5);
      } else {
        a2 = 0.5 * (a4 + a5);
      }
    } else if (e3 > 0.0 && e4 <= 0.0) {
      if (3.0 * std::abs(e3) < std::abs(e4)) {
        a2 = a3 + (a4 - a3) * (2.0 * e3) / (e3 - e4);
      } else if (3.0 * std::abs(e4) < std::abs(e3)) {
        a2 = a4 + (a4 - a3) * (2.0 * e4) / (e3 - e4);
      } else {
        a2 = 0.5 * (a4 + a3);
      }
    } else if (e3 <= 0.0 && e4 > 0.0) {
      if (3.0 * std::abs(e3) < std::abs(e4)) {
        a2 = a3 + (a3 - a4) * (2.0 * e3) / (e4 - e3);
      } else if (3.0 * std::abs(e4) < std::abs(e3)) {
        a2 = a4 + (a3 - a4) * (2.0 * e4) / (e4 - e3);
      } else {
        a2 = 0.5 * (a3 + a4);
      }
    } else {
      if (3.0 * std::abs(e1) < std::abs(e4)) {
        a2 = a1 + (a4 - a1) * (2.0 * e1) / (e1 - e4);
      } else if (3.0 * std::abs(e4) < std::abs(e1)) {
        a2 = a4 + (a4 - a1) * (2.0 * e4) / (e1 - e4);
      } else {
        a2 = 0.5 * (a4 + a1);
      }
    }

    auto trial2 = evaluate(a2);
    Real e2 = trial2.second;
    result.density = std::move(trial2.first);
    coefficient = a2;
    if (std::abs(e2) < kTolerance) {
      break;
    }
    if (e2 > 0.0) {
      a1 = a2;
      e1 = e2;
    } else {
      a5 = a2;
      e5 = e2;
    }
    if (e3 > 0.0) {
      a1 = std::max(a3, a1);
      e1 = std::min(e3, e1);
    } else {
      a5 = std::min(a3, a5);
      e5 = std::max(e3, e5);
    }
    if (e4 > 0.0) {
      a1 = std::max(a4, a1);
      e1 = std::min(e4, e1);
    } else {
      a5 = std::min(a4, a5);
      e5 = std::max(e4, e5);
    }
  }

  details.coefficient = coefficient;
  details.first_integral = first_integral;
  details.bracketed = bracketed;
  details.first_stage = result.density;
  details.root_residual = first_integral - integrate(result.density, weight);
  details.first_branch.resize(density.size(), TailFirstBranch::Raw);
  {
    const Real raw0 = density[0] + coefficient * sqrt_density[0];
    details.first_branch[0] = raw0 > 0.0 ? TailFirstBranch::Raw
                                        : TailFirstBranch::Zero;
    Real branch_previous = result.density[0];
    for (std::size_t k = 1; k < density.size(); ++k) {
      const Real raw = density[k] + coefficient * sqrt_density[k];
      TailFirstBranch branch = raw > 0.0 ? TailFirstBranch::Raw
                                         : TailFirstBranch::Zero;
      if (weight[k] > 0.0 && branch_previous > 0.0) {
        const Real limit = branch_previous * first_exp[k];
        const Real candidate = std::max(raw, 0.0);
        if (candidate > limit) branch = TailFirstBranch::Upper;
      }
      details.first_branch[k] = branch;
      branch_previous = result.density[k];
    }
  }

  result.density[0] = std::max(result.density[0], 0.0);
  Real previous = result.density[0];
  details.second_lower_active.assign(density.size(), false);
  for (std::size_t k = 1; k < result.density.size(); ++k) {
    const Real lower = previous * second_exp[k];
    details.second_lower_active[k] = result.density[k] < lower;
    result.density[k] = std::max(result.density[k], lower);
    previous = result.density[k];
  }
  details.second_stage = result.density;
  const Real second_integral = integrate(result.density, weight);
  details.second_integral = second_integral;
  if (std::abs(second_integral) > kTolerance) {
    for (Real& value : result.density) {
      value *= first_integral / second_integral;
    }
  }
  result.integral_error = first_integral - integrate(result.density, weight);
  details.result = result;
  return details;
}

}  // namespace detail

ReshapeResult tail_exponential_reshape(const std::vector<Real>& density,
                                       const std::vector<Real>& first_exp,
                                       const std::vector<Real>& second_exp,
                                       const std::vector<Real>& weight) {
  return detail::tail_exponential_reshape_details(
             density, first_exp, second_exp, weight)
      .result;
}

}  // namespace densityforge
